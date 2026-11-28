"""Profundidade por objeto com região e superfície comparáveis para LiDAR e ZED.

Uma cena sintética em camadas (fundo, chão, objeto, oclusores) é amostrada pelos
dois sensores: a ZED em todos os pixels, o LiDAR numa grade esparsa de varredura.
Assim, qualquer diferença entre as estimativas vem do estimador, não da cena.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.fusion import (  # noqa: E402
    CameraIntrinsics,
    GroundPlane,
    LidarDepthConfig,
    RegionConfig,
    SurfaceConfig,
    ZedDepthConfig,
    estimate_object_depths,
    estimate_zed_depth,
    project_lidar_points,
    reject_ground_points,
    select_projected_points,
)
from ot128.processing import GroundModel  # noqa: E402

K = CameraIntrinsics(320, 240, fx=300.0, fy=300.0, cx=160.0, cy=120.0)
CAMERA_HEIGHT_M = 1.0
# Frame óptico: y para baixo, então o chão é y = +h e a altura é h - y.
GROUND = GroundPlane(np.array([0.0, -1.0, 0.0]), CAMERA_HEIGHT_M)


@dataclass
class Scene:
    """Superfícies frontoparalelas em retângulos de pixels, mais chão e fundo."""

    background_m: float = 20.0
    with_ground: bool = True
    rects: list[tuple[tuple[float, float, float, float], float]] = field(default_factory=list)

    def depth_at(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        depth = np.full(u.shape, self.background_m)
        if self.with_ground:
            below = v > K.cy
            with np.errstate(divide="ignore"):
                ground = np.where(below, CAMERA_HEIGHT_M * K.fy / (v - K.cy), np.inf)
            depth = np.minimum(depth, ground)
        for (x1, y1, x2, y2), z in self.rects:
            inside = (u >= x1) & (u < x2) & (v >= y1) & (v < y2)
            depth = np.where(inside, np.minimum(depth, z), depth)
        return depth

    def zed_depth(self) -> np.ndarray:
        rows, cols = np.mgrid[0:K.height, 0:K.width]
        return self.depth_at(cols, rows).astype(np.float32)

    def lidar_points(self, step_u: float = 2.0, step_v: float = 3.0) -> np.ndarray:
        # Grade de varredura deslocada dos centros de pixel, como um LiDAR real.
        u, v = np.meshgrid(np.arange(0.3, K.width, step_u), np.arange(0.6, K.height, step_v))
        u, v = u.ravel(), v.ravel()
        z = self.depth_at(u, v)
        return np.column_stack(((u - K.cx) * z / K.fx, (v - K.cy) * z / K.fy, z))


def _object_on_ground(depth_m: float, height_m: float, u1: float, u2: float):
    """Retângulo de pixels de um objeto apoiado no chão à profundidade ``depth_m``."""
    v_bottom = K.cy + K.fy * CAMERA_HEIGHT_M / depth_m
    v_top = K.cy + K.fy * (CAMERA_HEIGHT_M - height_m) / depth_m
    return (u1, v_top, u2, v_bottom), depth_m


def _estimate(scene: Scene, bbox, *, ground=None, surface=None, region=None):
    return estimate_object_depths(
        project_lidar_points(scene.lidar_points(), np.eye(4), K),
        scene.zed_depth(),
        bbox,
        K,
        ground=ground,
        region=region or RegionConfig(),
        surface=surface or SurfaceConfig(),
        lidar=LidarDepthConfig(min_points=3),
        zed=ZedDepthConfig(min_pixels=20),
    )


# --- fundo -----------------------------------------------------------------------------

def test_background_dominating_the_box_does_not_win_for_either_sensor():
    # Objeto a 8 m ocupa ~30 % da caixa; o resto é fundo a 20 m.
    scene = Scene(with_ground=False, rects=[((140, 80, 164, 130), 8.0)])
    bbox = (130, 70, 180, 140)
    result = _estimate(scene, bbox)
    assert result.lidar.valid and result.zed.valid
    assert result.lidar.depth_m == pytest.approx(8.0, abs=0.01)
    assert result.zed.depth_m == pytest.approx(8.0, abs=0.01)
    assert result.lidar.method == result.zed.method == "front_surface+median"
    # Regressão da assimetria: a mediana da ROI inteira (estimador ZED antigo) cai no fundo.
    roi = scene.zed_depth()[70:140, 130:180]
    assert np.median(roi) == pytest.approx(20.0)


# --- chão ------------------------------------------------------------------------------

def test_ground_inside_the_box_biases_both_sensors_unless_removed():
    # Objeto baixo (0,4 m) a 8 m com caixa folgada embaixo: o chão à frente ocupa
    # mais linhas que o objeto e está mais perto (5–7,9 m).
    obj = _object_on_ground(8.0, 0.4, 120.0, 200.0)
    scene = Scene(rects=[obj])
    bbox = (118, 138, 202, 180)

    raw = _estimate(scene, bbox)
    assert raw.lidar.valid and raw.zed.valid
    assert raw.lidar.depth_m < 7.7 and raw.zed.depth_m < 7.7      # puxadas para o chão

    filtered = _estimate(scene, bbox, ground=GROUND, region=RegionConfig(ground_clearance_m=0.1))
    assert filtered.lidar.depth_m == pytest.approx(8.0, abs=0.01)
    assert filtered.zed.depth_m == pytest.approx(8.0, abs=0.01)
    assert filtered.lidar_ground_rejected > 0 and filtered.zed_ground_rejected > 0
    assert filtered.ground_filtered and not raw.ground_filtered
    assert filtered.lidar_points.rejected_ground == filtered.lidar_ground_rejected


def test_box_containing_only_ground_is_invalid_after_ground_removal():
    scene = Scene()
    bbox = (100, 200, 220, 240)                    # só chão a ~2,5–3,8 m
    raw = _estimate(scene, bbox)
    assert raw.lidar.valid and raw.zed.valid       # sem modelo de chão, o chão vira "objeto"
    filtered = _estimate(scene, bbox, ground=GROUND)
    assert not filtered.lidar.valid and not filtered.zed.valid
    assert filtered.lidar.reason == filtered.zed.reason == "insufficient_valid_samples"


# --- oclusão ---------------------------------------------------------------------------

def test_thin_occluder_in_front_is_ignored_by_both_sensors():
    # Poste a 4 m cobrindo ~8 % da caixa, à frente de um objeto a 8 m.
    scene = Scene(with_ground=False, rects=[((156, 60, 160, 160), 4.0), ((130, 60, 182, 160), 8.0)])
    bbox = (128, 58, 184, 162)
    result = _estimate(scene, bbox)
    assert result.lidar.depth_m == pytest.approx(8.0, abs=0.01)
    assert result.zed.depth_m == pytest.approx(8.0, abs=0.01)

    # Sem fração mínima de suporte (comportamento antigo), o poste vence nos dois sensores.
    legacy = _estimate(scene, bbox, surface=SurfaceConfig(min_support_fraction=0.0))
    assert legacy.lidar.depth_m == pytest.approx(4.0, abs=0.01)
    assert legacy.zed.depth_m == pytest.approx(4.0, abs=0.01)


def test_large_occluder_is_measured_consistently_by_both_sensors():
    # Oclusor cobrindo ~40 % da caixa: é a superfície frontal dominante que os dois
    # sensores veem. A detecção (caixa amodal) é que precisa ser julgada, não a fusão.
    scene = Scene(with_ground=False, rects=[((128, 58, 150, 162), 4.0), ((130, 60, 182, 160), 8.0)])
    result = _estimate(scene, (128, 58, 184, 162))
    assert result.lidar.depth_m == pytest.approx(4.0, abs=0.01)
    assert result.zed.depth_m == pytest.approx(4.0, abs=0.01)


# --- dados insuficientes ---------------------------------------------------------------

def test_tiny_far_object_has_too_few_samples_for_both_sensors():
    scene = Scene(with_ground=False, rects=[((150, 100, 154, 103), 30.0)])
    result = _estimate(scene, (150, 100, 154, 103))
    assert not result.lidar.valid and result.lidar.reason == "insufficient_valid_samples"
    assert not result.zed.valid and result.zed.reason == "insufficient_valid_samples"
    assert result.lidar.sample_count < 3 and result.zed.sample_count == 12


def test_invalid_zed_pixels_do_not_count_and_no_dominant_surface_is_reported():
    scene = Scene(with_ground=False, rects=[((130, 60, 182, 160), 8.0)])
    depth = scene.zed_depth()
    depth[:, :] = np.nan                           # superfície sem textura: nenhum pixel válido
    zed = estimate_zed_depth(depth, (128, 58, 184, 162), config=ZedDepthConfig(min_pixels=20))
    assert not zed.valid and zed.sample_count == 0

    # Dez superfícies separadas, cada uma com 10 % das amostras (< 15 %): nenhuma domina.
    stripes = np.repeat(np.arange(10) * 2.0 + 5.0, 10)[None, :].repeat(10, axis=0).astype(np.float32)
    result = estimate_zed_depth(stripes, (0, 0, 100, 10), config=ZedDepthConfig(min_pixels=20))
    assert not result.valid and result.reason == "no_dominant_surface"


# --- região comum ----------------------------------------------------------------------

def test_lidar_points_and_zed_pixels_share_the_same_membership_rule():
    # Um ponto LiDAR em cada centro de pixel; caixa com bordas fracionárias e erosão.
    rows, cols = np.mgrid[0:K.height, 0:K.width]
    z = np.full(cols.shape, 5.0)
    xyz = np.column_stack((((cols - K.cx) * z / K.fx).ravel(), ((rows - K.cy) * z / K.fy).ravel(), z.ravel()))
    projected = project_lidar_points(xyz, np.eye(4), K)
    bbox, erosion = (10.5, 20.2, 31.0, 40.7), 1.3

    lidar_pixels = {tuple(np.rint(uv).astype(int)) for uv in select_projected_points(projected, bbox, erosion).uv}
    zed = estimate_zed_depth(z, bbox, config=ZedDepthConfig(min_pixels=1), erosion_px=erosion)
    assert zed.sample_count == len(lidar_pixels)
    u1, v1, u2, v2 = 10.5 + 1.3, 20.2 + 1.3, 31.0 - 1.3, 40.7 - 1.3
    expected = {(u, v) for u in range(K.width) for v in range(K.height) if u1 <= u < u2 and v1 <= v < v2}
    assert lidar_pixels == expected


def test_object_depths_rejects_mismatched_images_and_ground_needs_intrinsics():
    scene = Scene(with_ground=False)
    projected = project_lidar_points(scene.lidar_points(), np.eye(4), K)
    with pytest.raises(ValueError, match="dimensões"):
        estimate_object_depths(projected, np.ones((10, 10)), (0, 0, 5, 5), K)
    other = CameraIntrinsics(640, 480, 300.0, 300.0, 320.0, 240.0)
    with pytest.raises(ValueError, match="imagens diferentes"):
        estimate_object_depths(projected, np.ones((480, 640)), (0, 0, 5, 5), other)
    with pytest.raises(ValueError, match="intrínsecos"):
        estimate_zed_depth(np.ones((240, 320)), (0, 0, 5, 5), ground=GROUND)


# --- plano do chão ---------------------------------------------------------------------

def test_ground_plane_transform_preserves_heights_and_adapts_processing_model():
    rng = np.random.default_rng(4)
    angle = np.deg2rad(25.0)
    transform = np.eye(4)
    transform[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    transform[:3, 3] = [0.1, -0.3, 0.25]
    lidar_plane = GroundPlane.from_ground_model(
        GroundModel(normal=np.array([0.0, 0.0, 1.0]), d=1.2, inliers=0, extent_m2=0.0)
    )
    points_lidar = rng.normal(0.0, 3.0, (50, 3))
    points_camera = points_lidar @ transform[:3, :3].T + transform[:3, 3]
    camera_plane = lidar_plane.transformed(transform)
    np.testing.assert_allclose(camera_plane.height(points_camera), lidar_plane.height(points_lidar))
    with pytest.raises(ValueError, match="unitária"):
        GroundPlane(np.array([0.0, 0.0, 2.0]), 1.0)


def test_reject_ground_points_keeps_projection_counters_consistent():
    scene = Scene()
    projected = project_lidar_points(scene.lidar_points(), np.eye(4), K)
    kept = reject_ground_points(projected, GROUND, 0.15)
    assert 0 < kept.rejected_ground < len(projected)
    assert len(kept) + kept.rejected_ground == len(projected)
    assert np.all(GROUND.height(kept.xyz_camera) >= 0.15)
