"""Núcleo NumPy para projetar e fundir profundidades do OT128 e da ZED.

Este módulo não depende de ROS, OpenCV ou de um detector específico.  A camada de
integração deve fornecer:

* pontos no frame do LiDAR e ``T_camera_lidar`` (LiDAR -> frame óptico);
* intrínsecos da imagem *retificada* usada pelo detector;
* caixas ``(x1, y1, x2, y2)`` e, opcionalmente, profundidade/confiança ZED.

Todas as profundidades produzidas aqui são o ``Z`` axial no frame óptico da
câmera, em metros.  Elas não são distâncias euclidianas ao sensor.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import numpy as np


__all__ = [
    "BoundingBox",
    "CameraIntrinsics",
    "ConfidenceConvention",
    "DepthEstimate",
    "DivergencePolicy",
    "FusionConfig",
    "FusionResult",
    "FusionSource",
    "FusionStrategy",
    "GroundPlane",
    "LidarCameraTransform",
    "LidarDepthConfig",
    "ObjectDepths",
    "PrimarySensor",
    "ProjectedPoints",
    "RegionConfig",
    "RobustStatistic",
    "SurfaceConfig",
    "ZedDepthConfig",
    "estimate_lidar_depth",
    "estimate_object_depths",
    "estimate_zed_depth",
    "fuse_depths",
    "project_lidar_points",
    "reject_ground_points",
    "select_projected_points",
    "transform_lidar_to_camera",
]


def _finite_number(value: float, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} deve ser um número finito") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} deve ser um número finito")
    return result


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or int(value) != value or int(value) <= 0:
        raise ValueError(f"{name} deve ser um inteiro positivo")
    return int(value)


def _nonnegative_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or int(value) != value or int(value) < 0:
        raise ValueError(f"{name} deve ser um inteiro não negativo")
    return int(value)


def _readonly(array: np.ndarray, dtype: np.dtype | type) -> np.ndarray:
    result = np.array(array, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class CameraIntrinsics:
    """Intrínsecos pinhole e dimensões da imagem retificada.

    ``fx``, ``fy``, ``cx`` e ``cy`` devem vir do ``CameraInfo`` correspondente
    exatamente à imagem usada pelo detector, já considerando resize/crop.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "width", _positive_int(self.width, "width"))
        object.__setattr__(self, "height", _positive_int(self.height, "height"))
        for name in ("fx", "fy", "cx", "cy"):
            object.__setattr__(self, name, _finite_number(getattr(self, name), name))
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("fx e fy devem ser positivos")

    @property
    def matrix(self) -> np.ndarray:
        """Retorna a matriz intrínseca 3x3."""
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class LidarCameraTransform:
    """Transformação homogênea rígida ``T_camera_lidar`` (4x4)."""

    matrix: np.ndarray

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError("T_camera_lidar deve ter shape (4, 4)")
        if not np.isfinite(matrix).all():
            raise ValueError("T_camera_lidar deve conter apenas valores finitos")
        if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-7, rtol=0.0):
            raise ValueError("a última linha de T_camera_lidar deve ser [0, 0, 0, 1]")
        rotation = matrix[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=1e-5):
            raise ValueError("a rotação de T_camera_lidar deve ser ortonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=1e-5):
            raise ValueError("a rotação de T_camera_lidar deve ter determinante +1")
        object.__setattr__(self, "matrix", _readonly(matrix, np.float64))


@dataclass(frozen=True)
class BoundingBox:
    """Caixa ``xyxy`` contínua; limites máximos são exclusivos na seleção."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2"):
            object.__setattr__(self, name, _finite_number(getattr(self, name), name))
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("bbox deve satisfazer x2 > x1 e y2 > y1")

    @classmethod
    def from_xyxy(cls, bbox: BoundingBox | Sequence[float] | np.ndarray) -> BoundingBox:
        """Converte um tipo local ou uma sequência ``(x1, y1, x2, y2)``."""
        if isinstance(bbox, cls):
            return bbox
        values = np.asarray(bbox, dtype=np.float64)
        if values.shape != (4,):
            raise ValueError("bbox deve ser uma sequência (x1, y1, x2, y2)")
        return cls(*values.tolist())

    def eroded(self, pixels: float = 0.0) -> BoundingBox | None:
        """Encolhe a caixa em ``pixels`` por lado; retorna ``None`` se ela sumir."""
        pixels = _finite_number(pixels, "erosion_px")
        if pixels < 0:
            raise ValueError("erosion_px não pode ser negativo")
        if 2.0 * pixels >= self.x2 - self.x1 or 2.0 * pixels >= self.y2 - self.y1:
            return None
        return BoundingBox(self.x1 + pixels, self.y1 + pixels, self.x2 - pixels, self.y2 - pixels)


@dataclass(frozen=True)
class ProjectedPoints:
    """Pontos projetados válidos e contadores dos descartes anteriores.

    ``source_indices`` permite recuperar intensidade, anel e timestamp na nuvem
    original. ``timestamp_ns`` (opcional) carrega o instante de disparo de cada
    ponto no relógio do OT128 através de projeção, caixa e filtro de chão. Os
    contadores de rejeição, somados aos pontos restantes, sempre resultam em
    ``input_count``.
    """

    uv: np.ndarray
    xyz_camera: np.ndarray
    source_indices: np.ndarray
    image_width: int
    image_height: int
    input_count: int
    rejected_nonfinite: int = 0
    rejected_behind: int = 0
    rejected_outside: int = 0
    rejected_bbox: int = 0
    rejected_ground: int = 0
    timestamp_ns: np.ndarray | None = None

    def __post_init__(self) -> None:
        uv = np.asarray(self.uv, dtype=np.float64)
        xyz = np.asarray(self.xyz_camera, dtype=np.float64)
        indices = np.asarray(self.source_indices, dtype=np.int64)
        if uv.ndim != 2 or uv.shape[1:] != (2,):
            raise ValueError("uv deve ter shape (N, 2)")
        if xyz.ndim != 2 or xyz.shape[1:] != (3,):
            raise ValueError("xyz_camera deve ter shape (N, 3)")
        if indices.ndim != 1 or not (len(uv) == len(xyz) == len(indices)):
            raise ValueError("uv, xyz_camera e source_indices devem ter o mesmo N")
        width = _positive_int(self.image_width, "image_width")
        height = _positive_int(self.image_height, "image_height")
        input_count = _nonnegative_int(self.input_count, "input_count")
        count_names = (
            "rejected_nonfinite",
            "rejected_behind",
            "rejected_outside",
            "rejected_bbox",
            "rejected_ground",
        )
        counts = []
        for name in count_names:
            count = _nonnegative_int(getattr(self, name), name)
            object.__setattr__(self, name, count)
            counts.append(count)
        if len(uv) + sum(counts) != input_count:
            raise ValueError("contadores de projeção não somam input_count")
        if len(uv):
            if not np.isfinite(uv).all() or not np.isfinite(xyz).all():
                raise ValueError("ProjectedPoints só pode conter coordenadas finitas")
            if np.any(xyz[:, 2] <= 0):
                raise ValueError("ProjectedPoints só pode conter Z positivo")
            if np.any(uv[:, 0] < 0) or np.any(uv[:, 0] >= width):
                raise ValueError("u fora da imagem")
            if np.any(uv[:, 1] < 0) or np.any(uv[:, 1] >= height):
                raise ValueError("v fora da imagem")
            if np.any(indices < 0) or np.any(indices >= input_count):
                raise ValueError("source_indices fora da nuvem de entrada")
        object.__setattr__(self, "uv", _readonly(uv, np.float64))
        object.__setattr__(self, "xyz_camera", _readonly(xyz, np.float64))
        object.__setattr__(self, "source_indices", _readonly(indices, np.int64))
        if self.timestamp_ns is not None:
            object.__setattr__(self, "timestamp_ns", _timestamps(self.timestamp_ns, len(uv)))
        object.__setattr__(self, "image_width", width)
        object.__setattr__(self, "image_height", height)
        object.__setattr__(self, "input_count", input_count)

    def __len__(self) -> int:
        return len(self.uv)

    @property
    def depth_m(self) -> np.ndarray:
        """Vista somente-leitura da profundidade axial de cada ponto."""
        return self.xyz_camera[:, 2]


def _timestamps(values: np.ndarray, count: int) -> np.ndarray:
    """Timestamps inteiros em ns; floats seriam arredondados em silêncio (2^53 ns ≈ 104 dias)."""
    array = np.asarray(values)
    if array.shape != (count,):
        raise ValueError(f"timestamp_ns deve ter shape ({count},)")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError("timestamp_ns deve ser inteiro (ns); não converta para float")
    return _readonly(array, np.int64)


def _points_array(points: np.ndarray) -> np.ndarray:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1:] != (3,):
        raise ValueError("points_lidar deve ter shape (N, 3)")
    return array


def _transform_object(transform: LidarCameraTransform | np.ndarray) -> LidarCameraTransform:
    if isinstance(transform, LidarCameraTransform):
        return transform
    return LidarCameraTransform(transform)


def transform_lidar_to_camera(
    points_lidar: np.ndarray,
    transform: LidarCameraTransform | np.ndarray,
) -> np.ndarray:
    """Aplica ``T_camera_lidar``; linhas NaN/Inf continuam inválidas no resultado."""
    points = _points_array(points_lidar)
    matrix = _transform_object(transform).matrix
    with np.errstate(invalid="ignore", over="ignore"):
        return points @ matrix[:3, :3].T + matrix[:3, 3]


def project_lidar_points(
    points_lidar: np.ndarray,
    transform: LidarCameraTransform | np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    timestamp_ns: np.ndarray | None = None,
) -> ProjectedPoints:
    """Transforma e projeta pontos, removendo inválidos, ``Z <= 0`` e fora da imagem.

    ``timestamp_ns`` (p.ex. ``Points.timestamp_ns``) é preservado por ponto no
    resultado, no relógio do OT128; nenhuma conversão de relógio é feita aqui.
    """
    if not isinstance(intrinsics, CameraIntrinsics):
        raise TypeError("intrinsics deve ser CameraIntrinsics")
    points = _points_array(points_lidar)
    xyz = transform_lidar_to_camera(points, transform)
    n_points = len(points)
    times = None if timestamp_ns is None else _timestamps(timestamp_ns, n_points)

    camera_finite = np.isfinite(points).all(axis=1) & np.isfinite(xyz).all(axis=1)
    positive = camera_finite & (xyz[:, 2] > 0.0)
    rejected_behind = int(np.count_nonzero(camera_finite & ~positive))

    positive_indices = np.flatnonzero(positive)
    positive_xyz = xyz[positive]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        uv = np.column_stack(
            (
                intrinsics.fx * positive_xyz[:, 0] / positive_xyz[:, 2] + intrinsics.cx,
                intrinsics.fy * positive_xyz[:, 1] / positive_xyz[:, 2] + intrinsics.cy,
            )
        )
    uv_finite = np.isfinite(uv).all(axis=1)
    inside = (
        uv_finite
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < intrinsics.width)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < intrinsics.height)
    )
    projection_nonfinite = int(np.count_nonzero(~uv_finite))
    rejected_nonfinite = int(np.count_nonzero(~camera_finite)) + projection_nonfinite
    rejected_outside = int(np.count_nonzero(uv_finite & ~inside))

    return ProjectedPoints(
        uv=uv[inside],
        xyz_camera=positive_xyz[inside],
        source_indices=positive_indices[inside],
        image_width=intrinsics.width,
        image_height=intrinsics.height,
        input_count=n_points,
        rejected_nonfinite=rejected_nonfinite,
        rejected_behind=rejected_behind,
        rejected_outside=rejected_outside,
        timestamp_ns=None if times is None else times[positive_indices[inside]],
    )


def select_projected_points(
    projected: ProjectedPoints,
    bbox: BoundingBox | Sequence[float] | np.ndarray,
    erosion_px: float = 0.0,
) -> ProjectedPoints:
    """Seleciona projeções dentro da bbox, opcionalmente erodida em pixels."""
    if not isinstance(projected, ProjectedPoints):
        raise TypeError("projected deve ser ProjectedPoints")
    box = BoundingBox.from_xyxy(bbox).eroded(erosion_px)
    if box is None:
        keep = np.zeros(len(projected), dtype=bool)
    else:
        u, v = projected.uv.T
        keep = (u >= box.x1) & (u < box.x2) & (v >= box.y1) & (v < box.y2)
    return _subset(projected, keep, "rejected_bbox")


def _subset(projected: ProjectedPoints, keep: np.ndarray, counter: str) -> ProjectedPoints:
    """Mantém ``keep`` e soma os descartados ao contador ``counter``."""
    counts = {
        name: getattr(projected, name)
        for name in (
            "rejected_nonfinite",
            "rejected_behind",
            "rejected_outside",
            "rejected_bbox",
            "rejected_ground",
        )
    }
    counts[counter] += len(projected) - int(np.count_nonzero(keep))
    return ProjectedPoints(
        uv=projected.uv[keep],
        xyz_camera=projected.xyz_camera[keep],
        source_indices=projected.source_indices[keep],
        image_width=projected.image_width,
        image_height=projected.image_height,
        input_count=projected.input_count,
        timestamp_ns=None if projected.timestamp_ns is None else projected.timestamp_ns[keep],
        **counts,
    )


@dataclass(frozen=True)
class GroundPlane:
    """Plano do chão com altura assinada ``h(p) = normal · p + offset_m``.

    ``normal`` é unitária e aponta para cima (para o lado do sensor), como em
    :class:`ot128.processing.GroundModel`. O plano vale no frame em que foi
    estimado; use :meth:`transformed` para levá-lo ao frame óptico da câmera antes
    de filtrar pontos projetados ou pixels da ZED.
    """

    normal: np.ndarray
    offset_m: float

    def __post_init__(self) -> None:
        normal = np.asarray(self.normal, dtype=np.float64)
        if normal.shape != (3,) or not np.isfinite(normal).all():
            raise ValueError("normal deve ser um vetor finito de 3 elementos")
        norm = float(np.linalg.norm(normal))
        if not np.isclose(norm, 1.0, atol=1e-6):
            raise ValueError("normal deve ser unitária")
        object.__setattr__(self, "normal", _readonly(normal / norm, np.float64))
        object.__setattr__(self, "offset_m", _finite_number(self.offset_m, "offset_m"))

    @classmethod
    def from_ground_model(cls, model: object) -> GroundPlane:
        """Adapta ``ot128.processing.GroundModel`` (atributos ``normal`` e ``d``)."""
        return cls(np.asarray(getattr(model, "normal"), dtype=np.float64), float(getattr(model, "d")))

    def height(self, points: np.ndarray) -> np.ndarray:
        """Altura assinada de pontos ``(..., 3)`` acima do plano, em metros."""
        array = np.asarray(points, dtype=np.float64)
        if array.shape[-1:] != (3,):
            raise ValueError("points deve ter shape (..., 3)")
        with np.errstate(invalid="ignore", over="ignore"):
            return array @ self.normal + self.offset_m

    def transformed(self, transform: LidarCameraTransform | np.ndarray) -> GroundPlane:
        """Expressa o plano no frame de destino de ``transform`` (ex.: ``T_camera_lidar``)."""
        matrix = _transform_object(transform).matrix
        normal = matrix[:3, :3] @ self.normal
        return GroundPlane(normal, self.offset_m - float(normal @ matrix[:3, 3]))


def reject_ground_points(
    projected: ProjectedPoints,
    ground_camera: GroundPlane,
    clearance_m: float,
) -> ProjectedPoints:
    """Descarta pontos com altura menor que ``clearance_m`` (inclui os abaixo do plano).

    ``ground_camera`` deve estar no frame óptico, o mesmo de ``xyz_camera``. Os
    descartes ficam em ``rejected_ground``.
    """
    if not isinstance(projected, ProjectedPoints):
        raise TypeError("projected deve ser ProjectedPoints")
    if not isinstance(ground_camera, GroundPlane):
        raise TypeError("ground_camera deve ser GroundPlane")
    clearance = _finite_number(clearance_m, "clearance_m")
    keep = ground_camera.height(projected.xyz_camera) >= clearance
    return _subset(projected, keep, "rejected_ground")


class RobustStatistic(str, Enum):
    MEDIAN = "median"
    TRIMMED_MEAN = "trimmed_mean"


def _statistic(value: RobustStatistic | str) -> RobustStatistic:
    try:
        return RobustStatistic(value)
    except ValueError as exc:
        raise ValueError("statistic deve ser 'median' ou 'trimmed_mean'") from exc


def _depth_limits(config: object) -> None:
    min_depth = _finite_number(getattr(config, "min_depth_m"), "min_depth_m")
    max_depth = float(getattr(config, "max_depth_m"))
    if np.isnan(max_depth):
        raise ValueError("max_depth_m não pode ser NaN")
    if min_depth < 0 or max_depth <= min_depth:
        raise ValueError("limites de profundidade inválidos")
    object.__setattr__(config, "min_depth_m", min_depth)
    object.__setattr__(config, "max_depth_m", max_depth)


@dataclass(frozen=True)
class SurfaceConfig:
    """Seleção da superfície frontal dominante, a MESMA para LiDAR e ZED.

    As amostras de profundidade da região são ordenadas e separadas em
    agrupamentos onde o salto excede ``cluster_gap_m``. Escolhe-se o agrupamento
    mais próximo com pelo menos ``min_support_fraction`` das amostras válidas (e
    o mínimo absoluto de cada sensor). A fração impede que um oclusor pequeno à
    frente (poste, cabo, borda) vença só por ter poucas amostras mais próximas; o
    "mais próximo" impede que um fundo denso domine a caixa. Em seguida, MAD e a
    estatística robusta resumem o agrupamento escolhido.

    ``min_support_fraction=0`` reproduz o antigo "primeiro agrupamento com o
    mínimo de pontos". O valor padrão é preliminar e deve ser ajustado em dados
    reais anotados.
    """

    cluster_gap_m: float = 0.5
    min_support_fraction: float = 0.15
    mad_scale: float = 3.5
    min_inlier_band_m: float = 0.03
    statistic: RobustStatistic | str = RobustStatistic.MEDIAN
    trim_fraction: float = 0.1

    def __post_init__(self) -> None:
        for name in ("cluster_gap_m", "min_support_fraction", "mad_scale", "min_inlier_band_m", "trim_fraction"):
            object.__setattr__(self, name, _finite_number(getattr(self, name), name))
        if self.cluster_gap_m <= 0:
            raise ValueError("cluster_gap_m deve ser positivo")
        if not 0.0 <= self.min_support_fraction <= 1.0:
            raise ValueError("min_support_fraction deve estar em [0, 1]")
        if self.mad_scale <= 0 or self.min_inlier_band_m < 0:
            raise ValueError("mad_scale deve ser positivo e min_inlier_band_m não negativo")
        if not 0.0 <= self.trim_fraction < 0.5:
            raise ValueError("trim_fraction deve estar em [0, 0.5)")
        object.__setattr__(self, "statistic", _statistic(self.statistic))


@dataclass(frozen=True)
class RegionConfig:
    """Região de amostragem comum aos dois sensores.

    A mesma caixa erodida e o mesmo afastamento do chão valem para pontos LiDAR e
    pixels da ZED, para que ambos meçam a mesma porção da cena.
    """

    erosion_px: float = 0.0
    ground_clearance_m: float = 0.15

    def __post_init__(self) -> None:
        for name in ("erosion_px", "ground_clearance_m"):
            object.__setattr__(self, name, _finite_number(getattr(self, name), name))
        if self.erosion_px < 0:
            raise ValueError("erosion_px não pode ser negativo")


@dataclass(frozen=True)
class LidarDepthConfig:
    """Parâmetros específicos do LiDAR: mínimo de pontos e faixa de alcance válida."""

    min_points: int = 3
    min_depth_m: float = 0.0
    max_depth_m: float = np.inf

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_points", _positive_int(self.min_points, "min_points"))
        _depth_limits(self)


class ConfidenceConvention(str, Enum):
    """Sentido da escala do mapa de confiança (na ZED, menor costuma ser melhor)."""

    LOWER_IS_BETTER = "lower_is_better"
    HIGHER_IS_BETTER = "higher_is_better"


@dataclass(frozen=True)
class ZedDepthConfig:
    """Parâmetros específicos da ZED: mínimo de pixels, faixa válida e confiança."""

    min_pixels: int = 20
    min_depth_m: float = 0.0
    max_depth_m: float = np.inf
    confidence_threshold: float | None = None
    confidence_convention: ConfidenceConvention | str = ConfidenceConvention.LOWER_IS_BETTER

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_pixels", _positive_int(self.min_pixels, "min_pixels"))
        _depth_limits(self)
        if self.confidence_threshold is not None:
            object.__setattr__(
                self,
                "confidence_threshold",
                _finite_number(self.confidence_threshold, "confidence_threshold"),
            )
        try:
            convention = ConfidenceConvention(self.confidence_convention)
        except ValueError as exc:
            raise ValueError("confidence_convention inválida") from exc
        object.__setattr__(self, "confidence_convention", convention)


@dataclass(frozen=True)
class DepthEstimate:
    """Estimativa individual, incluindo amostragem, dispersão e motivo auditável."""

    depth_m: float
    valid: bool
    sample_count: int = 0
    inlier_count: int = 0
    spread_m: float = np.nan
    method: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        depth = float(self.depth_m)
        samples = _nonnegative_int(self.sample_count, "sample_count")
        inliers = _nonnegative_int(self.inlier_count, "inlier_count")
        if inliers > samples:
            raise ValueError("inlier_count não pode exceder sample_count")
        if self.valid:
            if not np.isfinite(depth) or depth <= 0:
                raise ValueError("uma estimativa válida requer depth_m finito e positivo")
        elif not np.isnan(depth):
            raise ValueError("uma estimativa inválida deve usar depth_m=NaN")
        spread = float(self.spread_m)
        if not (np.isnan(spread) or (np.isfinite(spread) and spread >= 0)):
            raise ValueError("spread_m deve ser NaN ou finito e não negativo")
        object.__setattr__(self, "depth_m", depth)
        object.__setattr__(self, "sample_count", samples)
        object.__setattr__(self, "inlier_count", inliers)
        object.__setattr__(self, "spread_m", spread)

    @classmethod
    def invalid(cls, reason: str, sample_count: int = 0, method: str = "") -> DepthEstimate:
        return cls(np.nan, False, sample_count, 0, np.nan, method, reason)

    @classmethod
    def from_value(cls, depth_m: float, method: str = "external") -> DepthEstimate:
        """Adapta uma medição escalar; NaN, infinito e valores <= 0 viram inválidos."""
        value = float(depth_m)
        if not np.isfinite(value) or value <= 0:
            return cls.invalid("invalid_external_value", method=method)
        return cls(value, True, 1, 1, np.nan, method, "ok")


def _robust_inliers(
    values: np.ndarray,
    mad_scale: float,
    minimum_band: float,
) -> tuple[np.ndarray, float]:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust_sigma = 1.4826 * mad
    band = max(minimum_band, mad_scale * robust_sigma)
    inliers = values[np.abs(values - median) <= band]
    if not len(inliers):  # defensivo; a mediana sempre deveria sobreviver
        inliers = values[np.argmin(np.abs(values - median)) :][:1]
    inlier_median = float(np.median(inliers))
    inlier_mad = float(np.median(np.abs(inliers - inlier_median)))
    return inliers, 1.4826 * inlier_mad


def _location(values: np.ndarray, statistic: RobustStatistic, trim_fraction: float) -> float:
    if statistic is RobustStatistic.MEDIAN:
        return float(np.median(values))
    ordered = np.sort(values)
    trim = int(np.floor(len(ordered) * trim_fraction))
    if trim:
        ordered = ordered[trim:-trim]
    return float(np.mean(ordered))




def _surface_method(surface: SurfaceConfig) -> str:
    return f"front_surface+{surface.statistic.value}"


def _front_surface(values: np.ndarray, min_count: int, surface: SurfaceConfig) -> DepthEstimate:
    """Estimador compartilhado por LiDAR e ZED (ver :class:`SurfaceConfig`)."""
    method = _surface_method(surface)
    ordered = np.sort(np.asarray(values, dtype=np.float64))
    sample_count = len(ordered)
    if sample_count < min_count:
        return DepthEstimate.invalid("insufficient_valid_samples", sample_count, method)

    split_at = np.flatnonzero(np.diff(ordered) > surface.cluster_gap_m) + 1
    clusters = np.split(ordered, split_at)
    # A tolerância evita que 0,15 * 20 = 3,0000000000000004 vire 4 no ceil.
    needed = max(min_count, int(np.ceil(surface.min_support_fraction * sample_count - 1e-9)))
    foreground = next((cluster for cluster in clusters if len(cluster) >= needed), None)
    if foreground is None:
        return DepthEstimate.invalid("no_dominant_surface", sample_count, method)

    inliers, spread = _robust_inliers(foreground, surface.mad_scale, surface.min_inlier_band_m)
    if len(inliers) < min_count:
        return DepthEstimate.invalid("insufficient_robust_inliers", sample_count, method)
    depth = _location(inliers, surface.statistic, surface.trim_fraction)
    return DepthEstimate(depth, True, sample_count, len(inliers), spread, method, "ok")


def _lidar_depths(data: ProjectedPoints | np.ndarray) -> np.ndarray:
    if isinstance(data, ProjectedPoints):
        return np.asarray(data.depth_m, dtype=np.float64)
    array = np.asarray(data, dtype=np.float64)
    if array.ndim == 1:
        return array
    if array.ndim == 2 and array.shape[1:] == (3,):
        return array[:, 2]
    raise ValueError("pontos LiDAR devem ter shape (N, 3) ou profundidades shape (N,)")


def _check_type(value: object, expected: type, name: str) -> None:
    if not isinstance(value, expected):
        raise TypeError(f"{name} deve ser {expected.__name__}")


def estimate_lidar_depth(
    points_or_depths: ProjectedPoints | np.ndarray,
    config: LidarDepthConfig | None = None,
    surface: SurfaceConfig | None = None,
) -> DepthEstimate:
    """Profundidade da superfície frontal dominante entre os pontos fornecidos.

    Os pontos já devem estar restritos à região do objeto (caixa e, se houver
    modelo, sem chão). :func:`estimate_object_depths` faz isso de forma simétrica
    para LiDAR e ZED.
    """
    cfg = config or LidarDepthConfig()
    surface_cfg = surface or SurfaceConfig()
    _check_type(cfg, LidarDepthConfig, "config")
    _check_type(surface_cfg, SurfaceConfig, "surface")
    depths = _lidar_depths(points_or_depths)
    valid = np.isfinite(depths) & (depths > cfg.min_depth_m) & (depths <= cfg.max_depth_m)
    return _front_surface(depths[valid], cfg.min_points, surface_cfg)


def _roi_slices(
    shape: tuple[int, int],
    bbox: BoundingBox | Sequence[float] | np.ndarray,
    erosion_px: float,
) -> tuple[slice, slice] | None:
    box = BoundingBox.from_xyxy(bbox).eroded(erosion_px)
    if box is None:
        return None
    height, width = shape
    # Mesma regra de pertença dos pontos LiDAR (x1 <= u < x2): o pixel inteiro j
    # tem centro em u = j (convenção da matriz intrínseca), então entra se
    # x1 <= j < x2, isto é, j em [ceil(x1), ceil(x2)).
    x1 = max(0, int(np.ceil(box.x1)))
    y1 = max(0, int(np.ceil(box.y1)))
    x2 = min(width, int(np.ceil(box.x2)))
    y2 = min(height, int(np.ceil(box.y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return slice(y1, y2), slice(x1, x2)


@dataclass(frozen=True)
class _ZedSamples:
    values: np.ndarray
    ground_rejected: int
    reason: str = ""


def _zed_samples(
    depth_image_m: np.ndarray,
    bbox: BoundingBox | Sequence[float] | np.ndarray,
    confidence: np.ndarray | None,
    cfg: ZedDepthConfig,
    erosion_px: float,
    intrinsics: CameraIntrinsics | None,
    ground: GroundPlane | None,
    ground_clearance_m: float,
) -> _ZedSamples:
    depth = np.asarray(depth_image_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError("depth_image_m deve ter shape (H, W)")
    confidence_array = None
    if confidence is not None:
        confidence_array = np.asarray(confidence, dtype=np.float64)
        if confidence_array.shape != depth.shape:
            raise ValueError("confidence deve ter o mesmo shape de depth_image_m")
    if ground is not None and intrinsics is None:
        raise ValueError("remover o chão dos pixels exige os intrínsecos da imagem retificada")
    if intrinsics is not None and (intrinsics.height, intrinsics.width) != depth.shape:
        raise ValueError("depth_image_m deve ter as dimensões dos intrínsecos")
    empty = np.empty(0, dtype=np.float64)

    roi = _roi_slices(depth.shape, bbox, erosion_px)
    if roi is None:
        return _ZedSamples(empty, 0, "empty_roi")
    roi_depth = depth[roi]
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(roi_depth) & (roi_depth > cfg.min_depth_m) & (roi_depth <= cfg.max_depth_m)
    if cfg.confidence_threshold is not None:
        if confidence_array is None:
            return _ZedSamples(empty, 0, "confidence_required")
        roi_confidence = confidence_array[roi]
        valid &= np.isfinite(roi_confidence)
        if cfg.confidence_convention is ConfidenceConvention.LOWER_IS_BETTER:
            valid &= roi_confidence <= cfg.confidence_threshold
        else:
            valid &= roi_confidence >= cfg.confidence_threshold

    ground_rejected = 0
    if ground is not None:
        # Retroprojeção pinhole dos pixels válidos para o frame óptico.
        rows, cols = np.nonzero(valid)
        z = roi_depth[rows, cols]
        u = cols + roi[1].start
        v = rows + roi[0].start
        xyz = np.column_stack(
            ((u - intrinsics.cx) * z / intrinsics.fx, (v - intrinsics.cy) * z / intrinsics.fy, z)
        )
        near_ground = ground.height(xyz) < ground_clearance_m
        ground_rejected = int(np.count_nonzero(near_ground))
        valid[rows[near_ground], cols[near_ground]] = False
    return _ZedSamples(roi_depth[valid], ground_rejected)


def estimate_zed_depth(
    depth_image_m: np.ndarray,
    bbox: BoundingBox | Sequence[float] | np.ndarray,
    confidence: np.ndarray | None = None,
    config: ZedDepthConfig | None = None,
    surface: SurfaceConfig | None = None,
    *,
    erosion_px: float = 0.0,
    intrinsics: CameraIntrinsics | None = None,
    ground: GroundPlane | None = None,
    ground_clearance_m: float = 0.0,
) -> DepthEstimate:
    """Profundidade ``Z`` da superfície frontal dominante na ROI da ZED.

    Usa o mesmo estimador de :func:`estimate_lidar_depth`. ``ground`` (no frame
    óptico) exige ``intrinsics`` para retroprojetar os pixels.
    """
    cfg = config or ZedDepthConfig()
    surface_cfg = surface or SurfaceConfig()
    _check_type(cfg, ZedDepthConfig, "config")
    _check_type(surface_cfg, SurfaceConfig, "surface")
    samples = _zed_samples(
        depth_image_m, bbox, confidence, cfg, erosion_px, intrinsics, ground, ground_clearance_m
    )
    if samples.reason:
        return DepthEstimate.invalid(samples.reason, method=_surface_method(surface_cfg))
    return _front_surface(samples.values, cfg.min_pixels, surface_cfg)


@dataclass(frozen=True)
class ObjectDepths:
    """Estimativas LiDAR e ZED de um objeto, obtidas da mesma região.

    ``lidar_points`` são os pontos da região após caixa e chão, com
    ``source_indices`` para recuperar timestamps e intensidade na nuvem original.
    ``ground_filtered`` distingue "sem modelo de chão" de "nada a remover".
    """

    lidar: DepthEstimate
    zed: DepthEstimate
    lidar_points: ProjectedPoints
    ground_filtered: bool
    lidar_ground_rejected: int
    zed_ground_rejected: int


def estimate_object_depths(
    projected: ProjectedPoints,
    depth_image_m: np.ndarray,
    bbox: BoundingBox | Sequence[float] | np.ndarray,
    intrinsics: CameraIntrinsics,
    *,
    confidence: np.ndarray | None = None,
    ground: GroundPlane | None = None,
    region: RegionConfig | None = None,
    surface: SurfaceConfig | None = None,
    lidar: LidarDepthConfig | None = None,
    zed: ZedDepthConfig | None = None,
) -> ObjectDepths:
    """Estima as duas profundidades de um objeto com região e superfície comparáveis.

    Ambos os sensores usam a mesma caixa erodida (mesma regra de pertença), o
    mesmo filtro de chão e o mesmo estimador de superfície frontal. ``ground``
    deve estar no frame óptico, p. ex.
    ``GroundPlane.from_ground_model(modelo).transformed(T_camera_lidar)``. A
    profundidade da ZED deve estar registrada na mesma imagem retificada usada pelo
    detector e pela projeção.
    """
    _check_type(projected, ProjectedPoints, "projected")
    _check_type(intrinsics, CameraIntrinsics, "intrinsics")
    region_cfg = region or RegionConfig()
    surface_cfg = surface or SurfaceConfig()
    lidar_cfg = lidar or LidarDepthConfig()
    zed_cfg = zed or ZedDepthConfig()
    _check_type(region_cfg, RegionConfig, "region")
    if (projected.image_width, projected.image_height) != (intrinsics.width, intrinsics.height):
        raise ValueError("projected e intrinsics descrevem imagens diferentes")
    if ground is not None:
        _check_type(ground, GroundPlane, "ground")

    selected = select_projected_points(projected, bbox, region_cfg.erosion_px)
    in_box = len(selected)
    if ground is not None:
        selected = reject_ground_points(selected, ground, region_cfg.ground_clearance_m)
    lidar_estimate = estimate_lidar_depth(selected, lidar_cfg, surface_cfg)

    samples = _zed_samples(
        depth_image_m,
        bbox,
        confidence,
        zed_cfg,
        region_cfg.erosion_px,
        intrinsics,
        ground,
        region_cfg.ground_clearance_m,
    )
    if samples.reason:
        zed_estimate = DepthEstimate.invalid(samples.reason, method=_surface_method(surface_cfg))
    else:
        zed_estimate = _front_surface(samples.values, zed_cfg.min_pixels, surface_cfg)
    return ObjectDepths(
        lidar=lidar_estimate,
        zed=zed_estimate,
        lidar_points=selected,
        ground_filtered=ground is not None,
        lidar_ground_rejected=in_box - len(selected),
        zed_ground_rejected=samples.ground_rejected,
    )

class FusionSource(str, Enum):
    """Origem do valor emitido. ``BOTH`` só existe no modo ponderado experimental."""

    NONE = "NONE"
    LIDAR = "LIDAR"
    ZED = "ZED"
    BOTH = "BOTH"


class FusionStrategy(str, Enum):
    """Como combinar duas estimativas válidas e concordantes.

    ``PRIMARY_FALLBACK`` (padrão) emite o valor da fonte primária; a secundária só
    corrobora ou substitui quando a primária é inválida. ``WEIGHTED_EXPERIMENTAL``
    faz a média por inverso da variância e exige variâncias medidas.
    """

    PRIMARY_FALLBACK = "primary_fallback"
    WEIGHTED_EXPERIMENTAL = "weighted_experimental"


class PrimarySensor(str, Enum):
    LIDAR = "lidar"
    ZED = "zed"


class DivergencePolicy(str, Enum):
    """Ação quando LiDAR e ZED são válidos, mas incompatíveis.

    ``INVALIDATE`` (padrão) rejeita: sem evidência externa não se sabe qual sensor
    errou. ``KEEP_PRIMARY`` emite a primária assim mesmo, marcada como divergente.
    """

    INVALIDATE = "invalidate"
    KEEP_PRIMARY = "keep_primary"


def _optional_variance(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    variance = _finite_number(value, name)
    if variance <= 0:
        raise ValueError(f"{name} deve ser positiva")
    return variance


@dataclass(frozen=True)
class FusionConfig:
    """Política explícita de fusão: fonte primária, fallback e divergência.

    O padrão é LiDAR primário, ZED como fallback e rejeição de divergências. Não há
    pesos padrão: o modo ``WEIGHTED_EXPERIMENTAL`` só é aceito com
    ``lidar_variance_m2``, ``zed_variance_m2`` e ``variance_source`` (a
    caracterização de onde as variâncias vieram) informados explicitamente.
    """

    strategy: FusionStrategy | str = FusionStrategy.PRIMARY_FALLBACK
    primary: PrimarySensor | str = PrimarySensor.LIDAR
    allow_fallback: bool = True
    divergence_policy: DivergencePolicy | str = DivergencePolicy.INVALIDATE
    agreement_abs_m: float = 0.5
    agreement_rel: float = 0.1
    lidar_variance_m2: float | None = None
    zed_variance_m2: float | None = None
    variance_source: str | None = None

    def __post_init__(self) -> None:
        for name, enum in (
            ("strategy", FusionStrategy),
            ("primary", PrimarySensor),
            ("divergence_policy", DivergencePolicy),
        ):
            try:
                object.__setattr__(self, name, enum(getattr(self, name)))
            except ValueError as exc:
                raise ValueError(f"{name} inválido: {getattr(self, name)!r}") from exc
        if not isinstance(self.allow_fallback, (bool, np.bool_)):
            raise ValueError("allow_fallback deve ser booleano")
        object.__setattr__(self, "allow_fallback", bool(self.allow_fallback))
        for name in ("agreement_abs_m", "agreement_rel"):
            object.__setattr__(self, name, _finite_number(getattr(self, name), name))
        if self.agreement_abs_m < 0 or self.agreement_rel < 0:
            raise ValueError("tolerâncias de concordância não podem ser negativas")
        for name in ("lidar_variance_m2", "zed_variance_m2"):
            object.__setattr__(self, name, _optional_variance(getattr(self, name), name))

        weighted_inputs = (self.lidar_variance_m2, self.zed_variance_m2, self.variance_source)
        if self.strategy is FusionStrategy.WEIGHTED_EXPERIMENTAL:
            if self.lidar_variance_m2 is None or self.zed_variance_m2 is None:
                raise ValueError(
                    "weighted_experimental exige lidar_variance_m2 e zed_variance_m2 medidas; "
                    "não há variâncias padrão"
                )
            if not isinstance(self.variance_source, str) or not self.variance_source.strip():
                raise ValueError("weighted_experimental exige variance_source (origem das variâncias)")
        elif any(value is not None for value in weighted_inputs):
            raise ValueError("variâncias só são usadas em strategy=weighted_experimental")


@dataclass(frozen=True)
class FusionResult:
    """Resultado final com flags suficientes para reproduzir a decisão."""

    depth_m: float
    valid: bool
    source: FusionSource
    lidar_valid: bool
    zed_valid: bool
    lidar_depth_m: float
    zed_depth_m: float
    agreement: bool | None
    delta_m: float
    tolerance_m: float
    lidar_weight_used: float
    zed_weight_used: float
    reason: str
    strategy: FusionStrategy = FusionStrategy.PRIMARY_FALLBACK
    primary: PrimarySensor = PrimarySensor.LIDAR

    def __post_init__(self) -> None:
        try:
            source = FusionSource(self.source)
        except ValueError as exc:
            raise ValueError("source inválida") from exc
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "strategy", FusionStrategy(self.strategy))
        object.__setattr__(self, "primary", PrimarySensor(self.primary))
        if self.valid:
            if not np.isfinite(self.depth_m) or self.depth_m <= 0 or source is FusionSource.NONE:
                raise ValueError("resultado válido requer profundidade positiva e uma fonte")
        elif not np.isnan(self.depth_m) or source is not FusionSource.NONE:
            raise ValueError("resultado inválido requer depth_m=NaN e source=NONE")
        if source is FusionSource.BOTH and self.strategy is not FusionStrategy.WEIGHTED_EXPERIMENTAL:
            raise ValueError("source=BOTH só existe em strategy=weighted_experimental")


def _coerce_estimate(value: DepthEstimate | float | None, name: str) -> DepthEstimate:
    if isinstance(value, DepthEstimate):
        return value
    if value is None:
        return DepthEstimate.invalid(f"{name}_missing")
    try:
        return DepthEstimate.from_value(float(value), method="external")
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} deve ser DepthEstimate, número ou None") from exc


_SOURCE_OF = {PrimarySensor.LIDAR: FusionSource.LIDAR, PrimarySensor.ZED: FusionSource.ZED}


def fuse_depths(
    lidar: DepthEstimate | float | None,
    zed: DepthEstimate | float | None,
    config: FusionConfig | None = None,
) -> FusionResult:
    """Aplica a política de :class:`FusionConfig` às duas estimativas.

    Motivos (``reason``) possíveis: ``no_valid_source``, ``primary_unconfirmed``
    (secundária indisponível), ``fallback_lidar``/``fallback_zed``,
    ``primary_unavailable_no_fallback``, ``primary_confirmed``,
    ``agreement_weighted_experimental``, ``divergence_invalidated`` e
    ``divergence_kept_primary``. Medidas divergentes nunca são promediadas.
    """
    cfg = config or FusionConfig()
    if not isinstance(cfg, FusionConfig):
        raise TypeError("config deve ser FusionConfig")
    estimates = {
        PrimarySensor.LIDAR: _coerce_estimate(lidar, "lidar"),
        PrimarySensor.ZED: _coerce_estimate(zed, "zed"),
    }
    secondary_sensor = PrimarySensor.ZED if cfg.primary is PrimarySensor.LIDAR else PrimarySensor.LIDAR
    primary = estimates[cfg.primary]
    secondary = estimates[secondary_sensor]

    def result(
        source: FusionSource,
        depth_m: float,
        reason: str,
        agreement: bool | None = None,
        delta_m: float = np.nan,
        tolerance_m: float = np.nan,
        weights: tuple[float, float] = (0.0, 0.0),
    ) -> FusionResult:
        valid = source is not FusionSource.NONE
        return FusionResult(
            depth_m=float(depth_m) if valid else np.nan,
            valid=valid,
            source=source,
            lidar_valid=estimates[PrimarySensor.LIDAR].valid,
            zed_valid=estimates[PrimarySensor.ZED].valid,
            lidar_depth_m=estimates[PrimarySensor.LIDAR].depth_m,
            zed_depth_m=estimates[PrimarySensor.ZED].depth_m,
            agreement=agreement,
            delta_m=float(delta_m),
            tolerance_m=float(tolerance_m),
            lidar_weight_used=float(weights[0]),
            zed_weight_used=float(weights[1]),
            reason=reason,
            strategy=cfg.strategy,
            primary=cfg.primary,
        )

    def emit(sensor: PrimarySensor, reason: str, **kwargs) -> FusionResult:
        weights = (1.0, 0.0) if sensor is PrimarySensor.LIDAR else (0.0, 1.0)
        return result(_SOURCE_OF[sensor], estimates[sensor].depth_m, reason, weights=weights, **kwargs)

    if not primary.valid and not secondary.valid:
        return result(FusionSource.NONE, np.nan, "no_valid_source")
    if primary.valid and not secondary.valid:
        return emit(cfg.primary, "primary_unconfirmed")
    if not primary.valid:
        if cfg.allow_fallback:
            return emit(secondary_sensor, f"fallback_{secondary_sensor.value}")
        return result(FusionSource.NONE, np.nan, "primary_unavailable_no_fallback")

    delta = abs(primary.depth_m - secondary.depth_m)
    tolerance = max(cfg.agreement_abs_m, cfg.agreement_rel * min(primary.depth_m, secondary.depth_m))
    gate = {"delta_m": delta, "tolerance_m": tolerance}
    if delta > tolerance:
        if cfg.divergence_policy is DivergencePolicy.KEEP_PRIMARY:
            return emit(cfg.primary, "divergence_kept_primary", agreement=False, **gate)
        return result(FusionSource.NONE, np.nan, "divergence_invalidated", agreement=False, **gate)

    if cfg.strategy is FusionStrategy.PRIMARY_FALLBACK:
        return emit(cfg.primary, "primary_confirmed", agreement=True, **gate)

    inverse_lidar = 1.0 / cfg.lidar_variance_m2
    inverse_zed = 1.0 / cfg.zed_variance_m2
    lidar_weight = inverse_lidar / (inverse_lidar + inverse_zed)
    zed_weight = 1.0 - lidar_weight
    depth = lidar_weight * estimates[PrimarySensor.LIDAR].depth_m + zed_weight * estimates[PrimarySensor.ZED].depth_m
    return result(
        FusionSource.BOTH,
        depth,
        "agreement_weighted_experimental",
        agreement=True,
        weights=(lidar_weight, zed_weight),
        **gate,
    )
