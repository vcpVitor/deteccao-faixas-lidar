"""Persistencia e metricas offline para resultados de profundidade por objeto.

O modulo e deliberadamente independente de ROS e pandas.  Um registro representa
uma deteccao em um instante e conserva as medidas individuais, a decisao da fusao
e os dados minimos de qualidade necessarios para auditar o resultado depois.

Profundidades sao ``Z`` axial em metros no frame optico da camera.  Por contrato,
uma profundidade cuja flag de validade e falsa deve ser ``NaN``; celulas vazias no
CSV ficam reservadas para campos realmente opcionais (ground truth e tempos).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping, TextIO

import numpy as np

from .fusion import FusionSource


__all__ = [
    "CSV_FIELDS",
    "ObjectDepthRecord",
    "SourceMetrics",
    "DepthMetrics",
    "TimingSummary",
    "TemporalMetrics",
    "write_records_csv",
    "read_records_csv",
    "write_object_depth_csv",
    "read_object_depth_csv",
    "compute_source_metrics",
    "compute_depth_metrics",
    "compute_metrics",
    "compute_temporal_metrics",
]


# A ordem tambem faz parte do formato. Leitores rejeitam cabecalhos diferentes em
# vez de aceitar silenciosamente uma versao incompatível do conjunto de dados.
CSV_FIELDS = (
    "timestamp_ns",
    "object_id",
    "class_name",
    "detection_confidence",
    "lidar_depth_m",
    "stereo_depth_m",
    "fused_depth_m",
    "lidar_inlier_count",
    "stereo_valid_pixel_count",
    "sync_delta_ms",
    "lidar_valid",
    "stereo_valid",
    "fused_valid",
    "fusion_source",
    "fusion_reason",
    "ground_truth_m",
    "stage_timings_ms",
)


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} deve ser um inteiro nao negativo")
    try:
        converted = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} deve ser um inteiro nao negativo") from exc
    try:
        exact = converted == value
    except Exception:
        exact = False
    try:
        is_exact = bool(exact)
    except (TypeError, ValueError):
        is_exact = False
    if not is_exact or converted < 0:
        raise ValueError(f"{name} deve ser um inteiro nao negativo")
    return converted


def _flag(value: object, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} deve ser booleano")
    return bool(value)


def _float(value: object, name: str) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} deve ser numerico") from exc


def _depth(value: object, valid: bool, name: str) -> float:
    depth = _float(value, name)
    if valid:
        if not np.isfinite(depth) or depth <= 0.0:
            raise ValueError(f"{name} valido deve ser finito e positivo")
    elif not np.isnan(depth):
        raise ValueError(f"{name} invalido deve ser NaN")
    return depth


def _fusion_source(value: FusionSource | str) -> FusionSource:
    if isinstance(value, FusionSource):
        return value
    if isinstance(value, Enum):
        value = str(value.value)
    normalized = str(value).strip().upper()
    if normalized == "STEREO":
        normalized = "ZED"
    try:
        return FusionSource(normalized)
    except ValueError as exc:
        raise ValueError("fusion_source deve ser NONE, LIDAR, ZED/STEREO ou BOTH") from exc


def _stage_timings(
    timings: Mapping[str, float] | None,
) -> Mapping[str, float] | None:
    if timings is None:
        return None
    if not isinstance(timings, Mapping):
        raise ValueError("stage_timings_ms deve ser um mapeamento ou None")
    normalized: dict[str, float] = {}
    for raw_name, raw_value in timings.items():
        if not isinstance(raw_name, str) or not raw_name or raw_name.strip() != raw_name:
            raise ValueError("nomes de estagios devem ser strings nao vazias sem espacos externos")
        value = _float(raw_value, f"stage_timings_ms[{raw_name!r}]")
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("tempos por estagio devem ser finitos e nao negativos")
        normalized[raw_name] = value
    # Copia defensiva, ordem canonica e uma vista imutavel para manter o registro
    # realmente estavel mesmo se o dicionario fornecido pelo chamador for alterado.
    return MappingProxyType(dict(sorted(normalized.items())))


@dataclass(frozen=True)
class ObjectDepthRecord:
    """Resultado auditavel de uma deteccao e suas tres profundidades.

    ``sync_delta_ms`` e assinado e pode ser ``NaN`` quando nao houve pareamento.
    ``ground_truth_m`` e opcional; valores nao finitos ou nao positivos podem ser
    preservados no arquivo, mas nunca entram nas metricas de erro.

    ``fusion_reason`` copia ``FusionResult.reason`` (p.ex. ``primary_confirmed``,
    ``primary_unconfirmed``, ``fallback_zed``, ``divergence_invalidated``) para que o
    CSV distinga um valor corroborado de um valor de fonte unica.

    ``stage_timings_ms`` aceita nomes de estagio livres (por exemplo ``yolo``,
    ``projection`` e ``fusion``), sempre em milissegundos. A serializacao JSON
    dessa coluna ordena as chaves para produzir bytes reproduziveis.
    """

    timestamp_ns: int
    object_id: int
    class_name: str
    detection_confidence: float
    lidar_depth_m: float = np.nan
    stereo_depth_m: float = np.nan
    fused_depth_m: float = np.nan
    lidar_inlier_count: int = 0
    stereo_valid_pixel_count: int = 0
    sync_delta_ms: float = np.nan
    lidar_valid: bool = False
    stereo_valid: bool = False
    fused_valid: bool = False
    fusion_source: FusionSource | str = FusionSource.NONE
    fusion_reason: str = ""
    ground_truth_m: float | None = None
    stage_timings_ms: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        timestamp = _nonnegative_int(self.timestamp_ns, "timestamp_ns")
        object_id = _nonnegative_int(self.object_id, "object_id")
        if not isinstance(self.class_name, str) or not self.class_name:
            raise ValueError("class_name deve ser uma string nao vazia")
        confidence = _float(self.detection_confidence, "detection_confidence")
        if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("detection_confidence deve estar no intervalo [0, 1]")

        lidar_valid = _flag(self.lidar_valid, "lidar_valid")
        stereo_valid = _flag(self.stereo_valid, "stereo_valid")
        fused_valid = _flag(self.fused_valid, "fused_valid")
        lidar_depth = _depth(self.lidar_depth_m, lidar_valid, "lidar_depth_m")
        stereo_depth = _depth(self.stereo_depth_m, stereo_valid, "stereo_depth_m")
        fused_depth = _depth(self.fused_depth_m, fused_valid, "fused_depth_m")
        source = _fusion_source(self.fusion_source)
        if not isinstance(self.fusion_reason, str) or self.fusion_reason.strip() != self.fusion_reason:
            raise ValueError("fusion_reason deve ser uma string sem espacos externos")

        # Somente invariantes da decisao sao impostas. Em particular, NONE com
        # fontes individuais validas e permitido (p.ex. divergencia invalidada),
        # e nao exigimos que uma estimativa escolhida seja numericamente identica
        # a entrada porque politicas futuras podem aplicar calibracao/correcao.
        if fused_valid != (source is not FusionSource.NONE):
            raise ValueError("fused_valid e fusion_source sao inconsistentes")
        if source is FusionSource.LIDAR and not lidar_valid:
            raise ValueError("fusion_source=LIDAR requer lidar_valid")
        if source is FusionSource.ZED and not stereo_valid:
            raise ValueError("fusion_source=ZED requer stereo_valid")
        if source is FusionSource.BOTH and not (lidar_valid and stereo_valid):
            raise ValueError("fusion_source=BOTH requer LiDAR e estereo validos")

        lidar_count = _nonnegative_int(self.lidar_inlier_count, "lidar_inlier_count")
        stereo_count = _nonnegative_int(
            self.stereo_valid_pixel_count, "stereo_valid_pixel_count"
        )
        sync_delta = np.nan if self.sync_delta_ms is None else _float(
            self.sync_delta_ms, "sync_delta_ms"
        )
        if not (np.isnan(sync_delta) or np.isfinite(sync_delta)):
            raise ValueError("sync_delta_ms deve ser finito ou NaN")

        ground_truth = self.ground_truth_m
        if ground_truth is not None:
            ground_truth = _float(ground_truth, "ground_truth_m")
        timings = _stage_timings(self.stage_timings_ms)

        object.__setattr__(self, "timestamp_ns", timestamp)
        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "detection_confidence", confidence)
        object.__setattr__(self, "lidar_depth_m", lidar_depth)
        object.__setattr__(self, "stereo_depth_m", stereo_depth)
        object.__setattr__(self, "fused_depth_m", fused_depth)
        object.__setattr__(self, "lidar_inlier_count", lidar_count)
        object.__setattr__(self, "stereo_valid_pixel_count", stereo_count)
        object.__setattr__(self, "sync_delta_ms", sync_delta)
        object.__setattr__(self, "lidar_valid", lidar_valid)
        object.__setattr__(self, "stereo_valid", stereo_valid)
        object.__setattr__(self, "fused_valid", fused_valid)
        object.__setattr__(self, "fusion_source", source)
        object.__setattr__(self, "ground_truth_m", ground_truth)
        object.__setattr__(self, "stage_timings_ms", timings)

    @property
    def image_timestamp_ns(self) -> int:
        """Alias explicito para integracao com :class:`ot128.yolo.Detection2D`."""
        return self.timestamp_ns

    @property
    def zed_depth_m(self) -> float:
        """Alias da profundidade estereo, seguindo o nome comercial do sensor."""
        return self.stereo_depth_m

    @property
    def zed_valid(self) -> bool:
        return self.stereo_valid

    @property
    def zed_valid_pixel_count(self) -> int:
        return self.stereo_valid_pixel_count


def _format_float(value: float) -> str:
    value = float(value)
    if np.isnan(value):
        return "nan"
    if value == np.inf:
        return "inf"
    if value == -np.inf:
        return "-inf"
    # repr garante round-trip IEEE-754 no Python atual e evita dependencia do
    # locale (o delimitador decimal permanece um ponto).
    return repr(value)


def _record_row(record: ObjectDepthRecord) -> dict[str, str | int]:
    if not isinstance(record, ObjectDepthRecord):
        raise TypeError("records deve conter apenas ObjectDepthRecord")
    timings = ""
    if record.stage_timings_ms is not None:
        timings = json.dumps(
            dict(record.stage_timings_ms),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    return {
        "timestamp_ns": record.timestamp_ns,
        "object_id": record.object_id,
        "class_name": record.class_name,
        "detection_confidence": _format_float(record.detection_confidence),
        "lidar_depth_m": _format_float(record.lidar_depth_m),
        "stereo_depth_m": _format_float(record.stereo_depth_m),
        "fused_depth_m": _format_float(record.fused_depth_m),
        "lidar_inlier_count": record.lidar_inlier_count,
        "stereo_valid_pixel_count": record.stereo_valid_pixel_count,
        "sync_delta_ms": _format_float(record.sync_delta_ms),
        "lidar_valid": "1" if record.lidar_valid else "0",
        "stereo_valid": "1" if record.stereo_valid else "0",
        "fused_valid": "1" if record.fused_valid else "0",
        "fusion_source": record.fusion_source.value,
        "fusion_reason": record.fusion_reason,
        "ground_truth_m": (
            "" if record.ground_truth_m is None else _format_float(record.ground_truth_m)
        ),
        "stage_timings_ms": timings,
    }


def write_records_csv(
    path: str | Path | TextIO,
    records: Iterable[ObjectDepthRecord],
) -> None:
    """Escreve registros usando o schema e a ordem definidos em ``CSV_FIELDS``."""
    # Materializar antes de abrir evita deixar um arquivo parcialmente escrito se
    # o iteravel contiver um tipo incorreto no meio.
    rows = [_record_row(record) for record in records]

    def write(stream: TextIO) -> None:
        writer = csv.DictWriter(
            stream,
            fieldnames=CSV_FIELDS,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    if hasattr(path, "write"):
        write(path)  # type: ignore[arg-type]
        return
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        write(stream)


def _parse_bool(value: str, name: str) -> bool:
    if value == "1":
        return True
    if value == "0":
        return False
    raise ValueError(f"{name} deve ser 0 ou 1")


def _parse_timings(value: str) -> Mapping[str, float] | None:
    if value == "":
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("stage_timings_ms nao contem JSON valido") from exc
    if not isinstance(parsed, dict):
        raise ValueError("stage_timings_ms deve conter um objeto JSON")
    return parsed


def _parse_row(row: Mapping[str, str], line_number: int) -> ObjectDepthRecord:
    try:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("quantidade de colunas diferente do schema")
        return ObjectDepthRecord(
            timestamp_ns=int(row["timestamp_ns"]),
            object_id=int(row["object_id"]),
            class_name=row["class_name"],
            detection_confidence=float(row["detection_confidence"]),
            lidar_depth_m=float(row["lidar_depth_m"]),
            stereo_depth_m=float(row["stereo_depth_m"]),
            fused_depth_m=float(row["fused_depth_m"]),
            lidar_inlier_count=int(row["lidar_inlier_count"]),
            stereo_valid_pixel_count=int(row["stereo_valid_pixel_count"]),
            sync_delta_ms=float(row["sync_delta_ms"]),
            lidar_valid=_parse_bool(row["lidar_valid"], "lidar_valid"),
            stereo_valid=_parse_bool(row["stereo_valid"], "stereo_valid"),
            fused_valid=_parse_bool(row["fused_valid"], "fused_valid"),
            fusion_source=row["fusion_source"],
            fusion_reason=row["fusion_reason"],
            ground_truth_m=(
                None if row["ground_truth_m"] == "" else float(row["ground_truth_m"])
            ),
            stage_timings_ms=_parse_timings(row["stage_timings_ms"]),
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"registro CSV invalido na linha {line_number}: {exc}") from exc


def read_records_csv(path: str | Path | TextIO) -> list[ObjectDepthRecord]:
    """Le um CSV do avaliador, rejeitando mudancas silenciosas de schema."""

    def read(stream: TextIO) -> list[ObjectDepthRecord]:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(CSV_FIELDS):
            raise ValueError(
                "schema CSV incompativel: esperado "
                + ",".join(CSV_FIELDS)
            )
        return [_parse_row(row, reader.line_num) for row in reader]

    if hasattr(path, "read"):
        return read(path)  # type: ignore[arg-type]
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return read(stream)


# Nomes longos deixam o formato autoexplicativo em scripts; os nomes curtos
# acima continuam sendo a API principal, coerente com ``ot128.io``.
write_object_depth_csv = write_records_csv
read_object_depth_csv = read_records_csv


@dataclass(frozen=True)
class SourceMetrics:
    """Metricas de disponibilidade e erro de uma fonte de profundidade."""

    source: str
    total_eligible: int
    valid_count: int
    availability: float
    ground_truth_count: int
    mae_m: float
    rmse_m: float
    median_relative_error: float

    @property
    def eligible_count(self) -> int:
        return self.total_eligible

    @property
    def evaluated_count(self) -> int:
        """Quantidade usada em MAE, RMSE e erro relativo."""
        return self.ground_truth_count

    @property
    def availability_rate(self) -> float:
        return self.availability

    @property
    def median_relative_error_pct(self) -> float:
        return 100.0 * self.median_relative_error


# Alias semantico util para consumidores que preferem nomear a quantidade e nao
# sua origem. Mantemos uma unica classe para evitar formatos divergentes.
DepthMetrics = SourceMetrics


def _records_tuple(records: Iterable[ObjectDepthRecord]) -> tuple[ObjectDepthRecord, ...]:
    result = tuple(records)
    if not all(isinstance(record, ObjectDepthRecord) for record in result):
        raise TypeError("records deve conter apenas ObjectDepthRecord")
    return result


def _source_fields(source: str | Enum) -> tuple[str, str, str]:
    if isinstance(source, Enum):
        source = str(source.value)
    normalized = str(source).strip().lower()
    aliases = {
        "lidar": "lidar",
        "ot128": "lidar",
        "stereo": "stereo",
        "zed": "stereo",
        "fused": "fused",
        "fusion": "fused",
    }
    try:
        canonical = aliases[normalized]
    except KeyError as exc:
        raise ValueError("source deve ser lidar, stereo/zed ou fused") from exc
    return canonical, f"{canonical}_depth_m", f"{canonical}_valid"


def compute_source_metrics(
    records: Iterable[ObjectDepthRecord],
    source: str | Enum,
) -> SourceMetrics:
    """Calcula disponibilidade e erros de ``source``.

    Todo registro fornecido e elegivel para disponibilidade. Somente registros
    com a fonte valida **e** ground truth finito/positivo entram em MAE, RMSE e
    erro relativo; a ausencia de referencia nao e convertida em erro zero.
    """
    items = _records_tuple(records)
    canonical, depth_field, valid_field = _source_fields(source)
    valid = np.fromiter(
        (getattr(record, valid_field) for record in items),
        dtype=np.bool_,
        count=len(items),
    )
    valid_count = int(np.count_nonzero(valid))
    total = len(items)
    availability = valid_count / total if total else np.nan

    estimates: list[float] = []
    references: list[float] = []
    for record, is_valid in zip(items, valid):
        ground_truth = record.ground_truth_m
        if (
            is_valid
            and ground_truth is not None
            and np.isfinite(ground_truth)
            and ground_truth > 0.0
        ):
            estimates.append(float(getattr(record, depth_field)))
            references.append(float(ground_truth))

    if references:
        estimate_array = np.asarray(estimates, dtype=np.float64)
        reference_array = np.asarray(references, dtype=np.float64)
        errors = estimate_array - reference_array
        absolute_errors = np.abs(errors)
        mae = float(np.mean(absolute_errors))
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            relative_errors = absolute_errors / reference_array
        median_relative = float(np.median(relative_errors))
    else:
        mae = rmse = median_relative = np.nan

    return SourceMetrics(
        source=canonical,
        total_eligible=total,
        valid_count=valid_count,
        availability=float(availability),
        ground_truth_count=len(references),
        mae_m=mae,
        rmse_m=rmse,
        median_relative_error=median_relative,
    )


def compute_depth_metrics(
    records: Iterable[ObjectDepthRecord],
) -> dict[str, SourceMetrics]:
    """Retorna as mesmas metricas para LiDAR, estereo e fusao."""
    items = _records_tuple(records)
    return {
        source: compute_source_metrics(items, source)
        for source in ("lidar", "stereo", "fused")
    }


compute_metrics = compute_depth_metrics


@dataclass(frozen=True)
class TimingSummary:
    """Resumo de uma duracao de estagio, em milissegundos."""

    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    max_ms: float


@dataclass(frozen=True)
class TemporalMetrics:
    """Qualidade do pareamento e resumos dos tempos instrumentados."""

    total_eligible: int
    paired_count: int
    pairing_rate: float
    mean_sync_delta_ms: float
    mean_abs_sync_delta_ms: float
    median_abs_sync_delta_ms: float
    p95_abs_sync_delta_ms: float
    max_abs_sync_delta_ms: float
    tolerance_ms: float | None
    within_tolerance_count: int | None
    within_tolerance_rate: float
    stage_timings: Mapping[str, TimingSummary]

    @property
    def eligible_count(self) -> int:
        return self.total_eligible


def _timing_summary(values: list[float]) -> TimingSummary:
    array = np.asarray(values, dtype=np.float64)
    return TimingSummary(
        count=len(array),
        mean_ms=float(np.mean(array)),
        median_ms=float(np.median(array)),
        p95_ms=float(np.percentile(array, 95)),
        max_ms=float(np.max(array)),
    )


def compute_temporal_metrics(
    records: Iterable[ObjectDepthRecord],
    *,
    pairing_tolerance_ms: float | None = None,
) -> TemporalMetrics:
    """Resume ``sync_delta_ms``, pareamento e latencias opcionais por estagio.

    Um delta finito representa um par observado. Se uma tolerancia for fornecida,
    ``within_tolerance_rate`` usa todos os registros elegiveis como denominador,
    correspondendo a taxa de pareamento aceita (nao apenas a fracao dos pares).
    """
    items = _records_tuple(records)
    tolerance = pairing_tolerance_ms
    if tolerance is not None:
        tolerance = _float(tolerance, "pairing_tolerance_ms")
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("pairing_tolerance_ms deve ser finito e nao negativo")

    deltas = np.asarray([record.sync_delta_ms for record in items], dtype=np.float64)
    paired = np.isfinite(deltas)
    paired_values = deltas[paired]
    absolute = np.abs(paired_values)
    total = len(items)
    paired_count = len(paired_values)
    pairing_rate = paired_count / total if total else np.nan

    if paired_count:
        mean_delta = float(np.mean(paired_values))
        mean_abs = float(np.mean(absolute))
        median_abs = float(np.median(absolute))
        p95_abs = float(np.percentile(absolute, 95))
        max_abs = float(np.max(absolute))
    else:
        mean_delta = mean_abs = median_abs = p95_abs = max_abs = np.nan

    if tolerance is None:
        within_count: int | None = None
        within_rate = np.nan
    else:
        within_count = int(np.count_nonzero(absolute <= tolerance))
        within_rate = within_count / total if total else np.nan

    stages: dict[str, list[float]] = {}
    for record in items:
        if record.stage_timings_ms is None:
            continue
        for name, value in record.stage_timings_ms.items():
            stages.setdefault(name, []).append(value)
    summaries = MappingProxyType(
        {name: _timing_summary(stages[name]) for name in sorted(stages)}
    )

    return TemporalMetrics(
        total_eligible=total,
        paired_count=paired_count,
        pairing_rate=float(pairing_rate),
        mean_sync_delta_ms=mean_delta,
        mean_abs_sync_delta_ms=mean_abs,
        median_abs_sync_delta_ms=median_abs,
        p95_abs_sync_delta_ms=p95_abs,
        max_abs_sync_delta_ms=max_abs,
        tolerance_ms=tolerance,
        within_tolerance_count=within_count,
        within_tolerance_rate=float(within_rate),
        stage_timings=summaries,
    )
