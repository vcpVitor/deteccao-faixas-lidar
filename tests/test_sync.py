"""Timestamps por ponto, setor da câmera e trava de sincronização de relógios."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.decoder import Points, split_frames  # noqa: E402
from ot128.fusion import (  # noqa: E402
    CameraIntrinsics,
    GroundPlane,
    estimate_object_depths,
    project_lidar_points,
    reject_ground_points,
    select_projected_points,
)
from ot128.sync import (  # noqa: E402
    ClockModel,
    ClockNotValidatedError,
    camera_axis_azimuth_deg,
    fit_clock_model,
    frame_cut_for_camera_deg,
    nearest_pass_mask,
    pair_by_time,
    sector_pass_index,
    select_time_window,
    time_span,
)

# Câmera olhando para +Y do LiDAR (a "frente" do OT128): x_cam = x_lidar, y_cam = -z_lidar, z_cam = y_lidar.
T_FRONT = np.eye(4)
T_FRONT[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
# 110° de campo horizontal: fx = (640/2) / tan(55°).
K = CameraIntrinsics(640, 480, fx=320.0 / np.tan(np.radians(55.0)), fy=224.0, cx=320.0, cy=240.0)
PERIOD_NS = 100_000_000          # 10 Hz
T0_NS = 1_000_000_000_000


def _sweep(revolutions: float = 3.0, step_deg: float = 0.2) -> Points:
    """Varredura horizontal sintética a 10 m: azimute e tempo crescem juntos."""
    unwrapped = np.arange(0.0, 360.0 * revolutions, step_deg)
    az = np.radians(unwrapped % 360.0)
    n = len(unwrapped)
    return Points(
        x=(10.0 * np.sin(az)).astype(np.float32),
        y=(10.0 * np.cos(az)).astype(np.float32),
        z=np.zeros(n, np.float32),
        intensity=np.zeros(n, np.uint8),
        ring=np.zeros(n, np.uint16),
        return_index=np.zeros(n, np.uint8),
        timestamp_ns=T0_NS + np.rint(unwrapped / 360.0 * PERIOD_NS).astype(np.int64),
        distance=np.full(n, 10.0, np.float32),
        azimuth=(unwrapped % 360.0).astype(np.float32),
        elevation=np.zeros(n, np.float32),
        packet_index=np.arange(n, dtype=np.int64),
        unwrapped_azimuth=unwrapped,
    )


def _camera_sector_span_ms(frame_points: Points) -> float:
    projected = project_lidar_points(frame_points.xyz(), T_FRONT, K, timestamp_ns=frame_points.timestamp_ns)
    return time_span(projected.timestamp_ns).duration_ms


# --- setor da câmera e corte de quadro -------------------------------------------------

def test_camera_azimuth_and_opposite_frame_cut():
    assert camera_axis_azimuth_deg(T_FRONT) == pytest.approx(0.0)
    assert frame_cut_for_camera_deg(T_FRONT) == pytest.approx(180.0)
    # Câmera olhando para +X: z_cam = x_lidar, x_cam = -y_lidar (direita), y_cam = -z_lidar.
    looking_x = np.eye(4)
    looking_x[:3, :3] = [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]
    assert camera_axis_azimuth_deg(looking_x) == pytest.approx(90.0)
    assert frame_cut_for_camera_deg(looking_x) == pytest.approx(270.0)
    looking_minus_x = looking_x.copy()
    looking_minus_x[:3, :3] = [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]
    assert camera_axis_azimuth_deg(looking_minus_x) == pytest.approx(270.0)
    vertical = np.eye(4)                                              # eixo óptico = +Z do LiDAR
    with pytest.raises(ValueError, match="vertical"):
        camera_axis_azimuth_deg(vertical)


def test_default_cut_at_zero_mixes_two_passes_in_the_camera_sector():
    points = _sweep()
    complete = [f for f in split_frames(points, cut_deg=0.0) if f.complete]
    assert complete
    # Regressão: com corte em 0°, o setor frontal de um quadro junta o início e o fim da volta.
    assert _camera_sector_span_ms(complete[0].points) > 0.9 * PERIOD_NS / 1e6

    aligned = [f for f in split_frames(points, cut_deg=frame_cut_for_camera_deg(T_FRONT)) if f.complete]
    assert aligned
    for frame in aligned:
        # 110° de 360° a 10 Hz ≈ 30,6 ms, numa única passagem contínua.
        assert _camera_sector_span_ms(frame.points) == pytest.approx(110.0 / 360.0 * 100.0, abs=1.0)


def test_sector_pass_index_groups_each_pass_contiguously():
    points = _sweep()
    projected = project_lidar_points(points.xyz(), T_FRONT, K, timestamp_ns=points.timestamp_ns)
    passes = sector_pass_index(points.unwrapped_azimuth[projected.source_indices], camera_axis_azimuth_deg(T_FRONT))
    unique = np.unique(passes)
    assert len(unique) == 4                       # 3 voltas a partir de 0° tocam o setor 4 vezes
    for index in unique:
        span = time_span(projected.timestamp_ns[passes == index])
        assert span.duration_ms <= 110.0 / 360.0 * 100.0 + 1.0

    # Selecionar a passagem mais próxima de um instante (no relógio do OT128).
    target = T0_NS + 2 * PERIOD_NS + 5_000_000    # 5 ms após o centro do setor na 3ª volta
    chosen = nearest_pass_mask(projected.timestamp_ns, passes, target)
    span = time_span(projected.timestamp_ns[chosen])
    assert span.start_ns <= target <= span.end_ns
    window = select_time_window(projected.timestamp_ns, target - 2_000_000, target + 2_000_000)
    assert window.any() and np.all(chosen[window])


# --- preservação dos timestamps por ponto ----------------------------------------------

def test_point_timestamps_survive_projection_box_and_ground_filters():
    rng = np.random.default_rng(0)
    xyz = np.column_stack((rng.uniform(-3, 3, 500), rng.uniform(-1.0, 1.5, 500), rng.uniform(2, 12, 500)))
    stamps = T0_NS + rng.integers(0, PERIOD_NS, 500)
    camera = CameraIntrinsics(320, 240, 300.0, 300.0, 160.0, 120.0)
    projected = project_lidar_points(xyz, np.eye(4), camera, timestamp_ns=stamps)
    boxed = select_projected_points(projected, (60, 60, 260, 200))
    ground = GroundPlane(np.array([0.0, -1.0, 0.0]), 1.0)
    kept = reject_ground_points(boxed, ground, 0.15)
    for subset in (projected, boxed, kept):
        np.testing.assert_array_equal(subset.timestamp_ns, stamps[subset.source_indices])
        assert subset.timestamp_ns.dtype == np.int64

    depths = estimate_object_depths(projected, np.full((240, 320), 5.0), (60, 60, 260, 200), camera, ground=ground)
    np.testing.assert_array_equal(depths.lidar_points.timestamp_ns, stamps[depths.lidar_points.source_indices])
    assert time_span(depths.lidar_points.timestamp_ns).count == len(depths.lidar_points)

    with pytest.raises(ValueError, match="inteiro"):
        project_lidar_points(xyz, np.eye(4), camera, timestamp_ns=stamps.astype(np.float64))
    with pytest.raises(ValueError, match="shape"):
        project_lidar_points(xyz, np.eye(4), camera, timestamp_ns=stamps[:-1])
    assert project_lidar_points(xyz, np.eye(4), camera).timestamp_ns is None


# --- relógios --------------------------------------------------------------------------

def _arrivals(drift_ppm: float = 20.9, offset_ns: int = 1_500_000_000, seconds: int = 60):
    rng = np.random.default_rng(1)
    lidar = T0_NS + np.sort(rng.integers(0, seconds * 1_000_000_000, 20_000))
    elapsed = lidar - lidar[0]
    latency = 50_000 + rng.exponential(400_000, len(lidar)).astype(np.int64)   # só soma
    reference = lidar + offset_ns + np.rint(elapsed * drift_ppm * 1e-6).astype(np.int64) + latency
    return lidar, reference


def test_clock_fit_uses_lower_envelope_and_is_never_validated_by_itself():
    lidar, reference = _arrivals()
    model = fit_clock_model(lidar, reference, "host (teste)")
    assert model.drift_ppm == pytest.approx(20.9, abs=0.3)
    # O offset fica entre o verdadeiro e o verdadeiro + latência mínima (+ folga do mínimo amostrado).
    assert 1_500_000_000 <= model.offset_ns <= 1_500_000_000 + 100_000
    assert model.validated is False and model.fit_windows == 60
    with pytest.raises(ClockNotValidatedError):
        model.to_reference_ns(lidar[:3])


def test_pairing_is_refused_until_the_clock_is_explicitly_validated():
    lidar, reference = _arrivals()
    model = fit_clock_model(lidar, reference, "host (teste)")
    images = reference[::1000] - 50_000
    with pytest.raises(ClockNotValidatedError):
        pair_by_time(images, lidar, model, max_delta_ns=50_000_000)
    with pytest.raises(ValueError, match="evidence"):
        model.validated_with("", max_residual_ns=1_000_000)
    with pytest.raises(ValueError, match="excede"):
        model.validated_with("ensaio", max_residual_ns=0)
    with pytest.raises(ValueError, match="validation_evidence"):
        ClockModel(0, 0.0, 0, "host", validated=True)

    valid = model.validated_with("teste sintético: latência conhecida", max_residual_ns=1_000_000)
    indices, delta_ms = pair_by_time(images, lidar, valid, max_delta_ns=5_000_000)
    assert np.all(indices >= 0) and np.all(np.abs(delta_ms) <= 5.0)
    far = pair_by_time(np.array([reference[-1] + 10_000_000_000]), lidar, valid, max_delta_ns=5_000_000)
    assert far[0][0] == -1 and np.isnan(far[1][0])
