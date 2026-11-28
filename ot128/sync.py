"""Tempo por ponto do OT128, setor visto pela câmera e trava de sincronização.

O que este módulo faz, sempre no relógio do OT128:

* calcula o azimute do eixo óptico da câmera no frame do LiDAR e o ângulo de corte de
  quadro que mantém o setor da câmera inteiro dentro de uma única passagem do feixe;
* indexa as passagens do feixe pelo setor (``sector_pass_index``), resume e seleciona
  pontos por tempo (``time_span``, ``select_time_window``, ``nearest_pass_mask``);
* ajusta um modelo de relógio OT128 → referência pela envoltória inferior dos atrasos.

O que ele NÃO faz: declarar sincronização com a ZED. Converter tempos para outro relógio
exige um :class:`ClockModel` validado explicitamente (:meth:`ClockModel.validated_with`);
sem isso, :class:`ClockNotValidatedError`. Isso mantém a trava
``clocks_comparable: false`` de ``config/fusion/mvp_offline.yaml`` também no código.

Por que o corte importa: com o corte padrão em 0° (frente do sensor, +Y), um quadro
contém o início e o fim do setor frontal, disparados com ~1 revolução (~100 ms a 10 Hz)
de diferença. Uma câmera olhando para a frente veria dois instantes no mesmo quadro.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .fusion import LidarCameraTransform

__all__ = [
    "ClockModel",
    "ClockNotValidatedError",
    "TimeSpan",
    "camera_axis_azimuth_deg",
    "fit_clock_model",
    "frame_cut_for_camera_deg",
    "nearest_pass_mask",
    "pair_by_time",
    "sector_pass_index",
    "select_time_window",
    "time_span",
]


def _matrix(transform: LidarCameraTransform | np.ndarray) -> np.ndarray:
    if not isinstance(transform, LidarCameraTransform):
        transform = LidarCameraTransform(transform)
    return transform.matrix


def _int_ns(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} deve ser 1-D")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} deve ser inteiro em ns (float perde resolução)")
    return array.astype(np.int64, copy=False)


# --- geometria do setor -----------------------------------------------------------------

def camera_axis_azimuth_deg(transform: LidarCameraTransform | np.ndarray) -> float:
    """Azimute (convenção Hesai: 0° em +Y, 90° em +X) do eixo óptico ``+Z`` da câmera.

    ``transform`` é ``T_camera_lidar``; o eixo óptico no frame do LiDAR é ``R^T · ẑ``.
    """
    axis = _matrix(transform)[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    if np.hypot(axis[0], axis[1]) < 1e-6:
        raise ValueError("eixo óptico vertical: o azimute da câmera é indefinido")
    return float(np.degrees(np.arctan2(axis[0], axis[1])) % 360.0)


def frame_cut_for_camera_deg(transform: LidarCameraTransform | np.ndarray) -> float:
    """Ângulo de corte oposto à câmera, para ``FrameStream(cut_deg=...)``/``split_frames``.

    Com esse corte, cada quadro contém exatamente uma passagem contínua pelo setor da
    câmera (desde que o campo de visão horizontal seja menor que 360°).
    """
    return (camera_axis_azimuth_deg(transform) + 180.0) % 360.0


def sector_pass_index(
    unwrapped_azimuth_deg: np.ndarray,
    camera_azimuth_deg: float,
    sign: int = 1,
) -> np.ndarray:
    """Índice da passagem do feixe pelo setor da câmera, para cada ponto.

    Usa a mesma fórmula de quadro de ``ot128.stream.FrameStream`` com o corte oposto à
    câmera, então pontos com o mesmo índice pertencem a uma única passagem contínua
    pelo setor. ``unwrapped_azimuth_deg`` é ``Points.unwrapped_azimuth``; ``sign`` é o
    sentido de rotação (+1 no OT128).
    """
    if sign not in (-1, 1):
        raise ValueError("sign deve ser +1 ou -1")
    azimuth = np.asarray(unwrapped_azimuth_deg, dtype=np.float64)
    cut = float(camera_azimuth_deg) + 180.0
    return np.floor((sign * azimuth - sign * cut) / 360.0).astype(np.int64)


# --- estatística e seleção temporal (relógio do OT128) ---------------------------------

@dataclass(frozen=True)
class TimeSpan:
    """Intervalo de disparo de um conjunto de pontos, em ns do relógio do OT128."""

    count: int
    start_ns: int
    end_ns: int
    median_ns: int

    @property
    def duration_ms(self) -> float:
        return (self.end_ns - self.start_ns) / 1e6


def time_span(timestamp_ns: np.ndarray) -> TimeSpan | None:
    """Resumo de tempo; ``None`` sem pontos. A mediana é a inferior, exata em inteiros."""
    times = np.sort(_int_ns(timestamp_ns, "timestamp_ns"))
    if not len(times):
        return None
    return TimeSpan(len(times), int(times[0]), int(times[-1]), int(times[(len(times) - 1) // 2]))


def select_time_window(timestamp_ns: np.ndarray, start_ns: int, end_ns: int) -> np.ndarray:
    """Máscara ``start_ns <= t < end_ns`` (mesmo relógio dos timestamps)."""
    if int(end_ns) <= int(start_ns):
        raise ValueError("end_ns deve ser maior que start_ns")
    times = _int_ns(timestamp_ns, "timestamp_ns")
    return (times >= int(start_ns)) & (times < int(end_ns))


def nearest_pass_mask(timestamp_ns: np.ndarray, pass_index: np.ndarray, target_ns: int) -> np.ndarray:
    """Pontos da passagem cuja mediana de tempo está mais próxima de ``target_ns``.

    ``target_ns`` precisa estar no relógio do OT128; para usar o instante de uma imagem,
    converta-o antes com um :class:`ClockModel` validado.
    """
    times = _int_ns(timestamp_ns, "timestamp_ns")
    passes = np.asarray(pass_index)
    if passes.shape != times.shape:
        raise ValueError("pass_index e timestamp_ns devem ter o mesmo shape")
    if not len(times):
        return np.zeros(0, dtype=bool)
    best, best_delta = None, None
    for index in np.unique(passes):
        delta = abs(time_span(times[passes == index]).median_ns - int(target_ns))
        if best_delta is None or delta < best_delta:
            best, best_delta = index, delta
    return passes == best


# --- modelo de relógio ------------------------------------------------------------------

class ClockNotValidatedError(RuntimeError):
    """Tentativa de comparar relógios sem um modelo validado."""


@dataclass(frozen=True)
class ClockModel:
    """Relação ``t_ref ≈ t_lidar + offset_ns + drift_ppm·1e-6·(t_lidar − epoch_ns)``.

    ``reference`` nomeia o relógio de destino (p.ex. "host Windows, dumpcap"). O
    ``offset_ns`` estimado por chegada de pacotes inclui o menor atraso de rede, que
    não é observável só com esses dados. ``validated`` só é verdadeiro via
    :meth:`validated_with`, que exige evidência e um requisito de resíduo.
    """

    offset_ns: int
    drift_ppm: float
    epoch_ns: int
    reference: str
    residual_p99_ns: int | None = None
    fit_windows: int = 0
    validated: bool = False
    validation_evidence: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.reference, str) or not self.reference.strip():
            raise ValueError("reference deve nomear o relógio de destino")
        if not np.isfinite(float(self.drift_ppm)):
            raise ValueError("drift_ppm deve ser finito")
        if self.validated and not self.validation_evidence.strip():
            raise ValueError("um modelo validado precisa de validation_evidence")

    def validated_with(self, evidence: str, max_residual_ns: int) -> ClockModel:
        """Retorna uma cópia validada se o resíduo do ajuste cumprir o requisito.

        ``evidence`` descreve o ensaio independente que confirmou o modelo (p.ex. um
        evento visto pelos dois sensores). Este método não substitui esse ensaio: ele
        apenas impede declarar validação sem registrá-lo.
        """
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("evidence é obrigatória para validar o relógio")
        if self.residual_p99_ns is None:
            raise ValueError("o modelo não tem resíduo de ajuste para comparar")
        if self.residual_p99_ns > int(max_residual_ns):
            raise ValueError(
                f"resíduo p99 {self.residual_p99_ns} ns excede o requisito {int(max_residual_ns)} ns"
            )
        return replace(self, validated=True, validation_evidence=evidence.strip())

    def to_reference_ns(self, lidar_ns: np.ndarray) -> np.ndarray:
        """Converte timestamps do OT128 para o relógio de referência (exige validação)."""
        if not self.validated:
            raise ClockNotValidatedError(
                "relógios OT128 e referência não validados: não compare nem pareie timestamps"
            )
        times = _int_ns(np.atleast_1d(lidar_ns), "lidar_ns")
        elapsed = (times - self.epoch_ns).astype(np.float64)
        correction = np.rint(elapsed * self.drift_ppm * 1e-6).astype(np.int64)
        return times + int(self.offset_ns) + correction


def fit_clock_model(
    lidar_ns: np.ndarray,
    reference_ns: np.ndarray,
    reference: str,
    window_ns: int = 1_000_000_000,
) -> ClockModel:
    """Ajusta offset e deriva pela envoltória inferior de ``reference − lidar``.

    Pares típicos: timestamp do pacote OT128 e instante de chegada no host. O atraso de
    chegada só soma, então o mínimo de cada janela de ``window_ns`` aproxima o caminho
    mais rápido; a reta é ajustada sobre esses mínimos. O resultado volta sempre com
    ``validated=False``.
    """
    lidar = _int_ns(lidar_ns, "lidar_ns")
    ref = _int_ns(reference_ns, "reference_ns")
    if lidar.shape != ref.shape:
        raise ValueError("lidar_ns e reference_ns devem ter o mesmo shape")
    if int(window_ns) <= 0:
        raise ValueError("window_ns deve ser positivo")
    order = np.argsort(lidar, kind="stable")
    lidar, ref = lidar[order], ref[order]
    epoch = int(lidar[0]) if len(lidar) else 0
    window = (lidar - epoch) // int(window_ns)
    starts = np.flatnonzero(np.r_[True, np.diff(window) != 0]) if len(lidar) else np.empty(0, int)
    if len(starts) < 3:
        raise ValueError("são necessárias ao menos 3 janelas para estimar offset e deriva")
    delay = ref - lidar
    lowest = np.array([start + np.argmin(delay[start:stop]) for start, stop in zip(starts, np.r_[starts[1:], len(delay)])])
    x = (lidar[lowest] - epoch).astype(np.float64)
    y = (delay[lowest] - delay[lowest[0]]).astype(np.float64)   # centrado: evita perder ns no float
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (intercept + slope * x)
    return ClockModel(
        offset_ns=int(delay[lowest[0]]) + int(round(intercept)),
        drift_ppm=float(slope * 1e6),
        epoch_ns=epoch,
        reference=reference,
        residual_p99_ns=int(np.ceil(np.percentile(np.abs(residual), 99))),
        fit_windows=len(starts),
    )


def pair_by_time(
    reference_ns: np.ndarray,
    lidar_ns: np.ndarray,
    clock: ClockModel,
    max_delta_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Para cada instante de referência, o índice do timestamp LiDAR mais próximo.

    Retorna ``(indices, delta_ms)`` com ``-1``/``NaN`` quando o par mais próximo excede
    ``max_delta_ns``. ``delta_ms = t_lidar_convertido − t_ref``. Recusa relógio não
    validado.
    """
    converted = clock.to_reference_ns(lidar_ns)          # levanta se não validado
    targets = _int_ns(np.atleast_1d(reference_ns), "reference_ns")
    if not len(converted):
        return np.full(len(targets), -1, np.int64), np.full(len(targets), np.nan)
    order = np.argsort(converted, kind="stable")
    ordered = converted[order]
    right = np.clip(np.searchsorted(ordered, targets), 0, len(ordered) - 1)
    left = np.clip(right - 1, 0, len(ordered) - 1)
    use_left = np.abs(ordered[left] - targets) <= np.abs(ordered[right] - targets)
    nearest = np.where(use_left, left, right)
    delta = ordered[nearest] - targets
    ok = np.abs(delta) <= int(max_delta_ns)
    indices = np.where(ok, order[nearest], -1).astype(np.int64)
    return indices, np.where(ok, delta / 1e6, np.nan)
