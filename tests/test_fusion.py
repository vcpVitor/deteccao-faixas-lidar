"""Testes sintéticos do núcleo offline de fusão."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.fusion import (  # noqa: E402
    BoundingBox,
    CameraIntrinsics,
    ConfidenceConvention,
    DepthEstimate,
    DivergencePolicy,
    FusionConfig,
    FusionSource,
    FusionStrategy,
    LidarCameraTransform,
    LidarDepthConfig,
    PrimarySensor,
    ProjectedPoints,
    RobustStatistic,
    SurfaceConfig,
    ZedDepthConfig,
    estimate_lidar_depth,
    estimate_zed_depth,
    fuse_depths,
    project_lidar_points,
    select_projected_points,
    transform_lidar_to_camera,
)


def test_transform_and_rectified_pinhole_projection_with_filtering():
    intrinsics = CameraIntrinsics(width=100, height=80, fx=10, fy=20, cx=50, cy=40)
    matrix = np.eye(4)
    matrix[:3, 3] = [1.0, 0.0, 0.0]
    points = np.array(
        [
            [0.0, 0.0, 4.0],       # camera=(1,0,4), uv=(52.5,40)
            [-1.0, 1.0, 2.0],      # camera=(0,1,2), uv=(50,50)
            [np.nan, 0.0, 2.0],    # não finito
            [0.0, 0.0, 0.0],       # Z == 0
            [0.0, 0.0, -1.0],      # atrás da câmera
            [20.0, 0.0, 1.0],      # fora da imagem
        ]
    )

    transformed = transform_lidar_to_camera(points[:2], matrix)
    np.testing.assert_allclose(transformed, [[1, 0, 4], [0, 1, 2]])

    projected = project_lidar_points(points, matrix, intrinsics)
    np.testing.assert_allclose(projected.uv, [[52.5, 40.0], [50.0, 50.0]])
    np.testing.assert_allclose(projected.depth_m, [4.0, 2.0])
    np.testing.assert_array_equal(projected.source_indices, [0, 1])
    assert projected.rejected_nonfinite == 1
    assert projected.rejected_behind == 2
    assert projected.rejected_outside == 1
    assert len(projected) + sum(
        (
            projected.rejected_nonfinite,
            projected.rejected_behind,
            projected.rejected_outside,
            projected.rejected_bbox,
        )
    ) == len(points)


def test_geometry_validation_rejects_wrong_direction_or_intrinsics():
    reflected = np.eye(4)
    reflected[0, 0] = -1
    with pytest.raises(ValueError, match="determinante"):
        LidarCameraTransform(reflected)
    with pytest.raises(ValueError, match="fx e fy"):
        CameraIntrinsics(640, 480, 0.0, 500.0, 320.0, 240.0)
    with pytest.raises(ValueError, match="shape"):
        project_lidar_points(np.ones((3, 4)), np.eye(4), CameraIntrinsics(10, 10, 1, 1, 5, 5))


def test_bbox_selection_accepts_xyxy_array_and_optional_erosion():
    projected = ProjectedPoints(
        uv=np.array([[10.0, 10.0], [12.0, 12.0], [19.0, 19.0], [25.0, 25.0]]),
        xyz_camera=np.array([[0, 0, 4], [0, 0, 5], [0, 0, 6], [0, 0, 7]], dtype=float),
        source_indices=np.arange(4),
        image_width=40,
        image_height=30,
        input_count=4,
    )

    selected = select_projected_points(projected, np.array([9, 9, 20, 20]), erosion_px=3)
    np.testing.assert_allclose(selected.uv, [[12.0, 12.0]])
    np.testing.assert_array_equal(selected.source_indices, [1])
    assert selected.rejected_bbox == 3
    assert len(select_projected_points(projected, (9, 9, 20, 20))) == 3
    assert len(select_projected_points(projected, BoundingBox(9, 9, 20, 20), erosion_px=6)) == 0


def test_lidar_depth_without_support_fraction_keeps_legacy_front_cluster():
    # min_support_fraction=0 reproduz o antigo "primeiro cluster com min_points":
    # um objeto com 4 % das amostras ainda vence o fundo denso.
    rng = np.random.default_rng(12)
    isolated_near_outlier = np.array([1.0])
    object_surface = np.array([4.95, 5.00, 5.02, 5.03, 5.05, 5.34])
    dense_background = rng.normal(12.0, 0.04, 150)
    invalid = np.array([np.nan, np.inf, 0.0, -2.0])
    depths = np.concatenate([dense_background, invalid, object_surface, isolated_near_outlier])

    result = estimate_lidar_depth(
        depths,
        LidarDepthConfig(min_points=3),
        SurfaceConfig(cluster_gap_m=0.5, min_support_fraction=0.0, min_inlier_band_m=0.03),
    )
    assert result.valid
    assert result.depth_m == pytest.approx(5.02, abs=0.03)
    assert result.inlier_count == 5      # 5,34 m é rejeitado pelo MAD
    assert result.sample_count == 157   # positivos finitos, incluindo fundo/outliers
    assert result.method == "front_surface+median"


def test_lidar_depth_supports_xyz_and_invalidates_sparse_returns():
    xyz = np.array([[1, 2, 6.0], [2, 3, 6.1], [3, 4, 5.9]])
    result = estimate_lidar_depth(xyz, LidarDepthConfig(min_points=3))
    assert result.valid and result.depth_m == pytest.approx(6.0)

    sparse = estimate_lidar_depth(np.array([4.0, np.nan]), LidarDepthConfig(min_points=2))
    assert not sparse.valid and np.isnan(sparse.depth_m)
    assert sparse.reason == "insufficient_valid_samples"


def test_zed_roi_rejects_bad_depth_confidence_and_outlier():
    depth = np.full((8, 8), 99.0)
    depth[1:7, 1:7] = 6.0
    depth[1, 1] = np.nan
    depth[1, 2] = np.inf
    depth[1, 3] = 0.0
    depth[1, 4] = -1.0
    depth[2, 2] = 50.0          # outlier de profundidade com boa confiança
    confidence = np.full_like(depth, 10.0)
    confidence[3, 1:6] = 90.0  # cinco pixels rejeitados; menor é melhor na ZED

    result = estimate_zed_depth(
        depth,
        (1, 1, 7, 7),
        confidence,
        ZedDepthConfig(min_pixels=10, confidence_threshold=50.0),
    )
    assert result.valid
    assert result.depth_m == pytest.approx(6.0)
    assert result.sample_count == 27
    assert result.inlier_count == 26
    assert result.spread_m == pytest.approx(0.0)


def test_zed_confidence_is_optional_but_required_when_threshold_configured():
    depth = np.full((6, 6), 5.0)
    missing = estimate_zed_depth(
        depth,
        (0, 0, 6, 6),
        config=ZedDepthConfig(min_pixels=4, confidence_threshold=50),
    )
    assert not missing.valid and missing.reason == "confidence_required"

    confidence = np.zeros_like(depth)
    confidence[2:4, 2:4] = 0.9
    selected = estimate_zed_depth(
        depth,
        (0, 0, 6, 6),
        confidence,
        ZedDepthConfig(
            min_pixels=4,
            confidence_threshold=0.8,
            confidence_convention=ConfidenceConvention.HIGHER_IS_BETTER,
        ),
    )
    assert selected.valid and selected.sample_count == 4


def test_zed_bbox_erosion_avoids_border_background_and_trimmed_mean_works():
    depth = np.full((6, 6), 20.0)
    depth[1:5, 1:5] = 5.0
    result = estimate_zed_depth(
        depth,
        [0, 0, 6, 6],
        config=ZedDepthConfig(min_pixels=10),
        surface=SurfaceConfig(statistic=RobustStatistic.TRIMMED_MEAN, trim_fraction=0.1),
        erosion_px=1,
    )
    assert result.valid
    assert result.sample_count == 16
    assert result.depth_m == pytest.approx(5.0)


def test_default_policy_is_primary_lidar_with_fallback_and_rejection_and_no_weights():
    cfg = FusionConfig()
    assert cfg.strategy is FusionStrategy.PRIMARY_FALLBACK
    assert cfg.primary is PrimarySensor.LIDAR and cfg.allow_fallback
    assert cfg.divergence_policy is DivergencePolicy.INVALIDATE
    assert cfg.lidar_variance_m2 is None and cfg.zed_variance_m2 is None


def test_agreement_confirms_the_primary_value_instead_of_averaging():
    result = fuse_depths(8.0, 8.4, FusionConfig(agreement_abs_m=0.5, agreement_rel=0.0))
    assert result.valid and result.source is FusionSource.LIDAR
    assert result.depth_m == 8.0                       # nada de média 1:1
    assert result.agreement is True and result.reason == "primary_confirmed"
    assert (result.lidar_weight_used, result.zed_weight_used) == (1.0, 0.0)
    assert result.delta_m == pytest.approx(0.4) and result.tolerance_m == pytest.approx(0.5)

    zed_primary = fuse_depths(8.0, 8.4, FusionConfig(primary=PrimarySensor.ZED, agreement_rel=0.0))
    assert zed_primary.source is FusionSource.ZED and zed_primary.depth_m == 8.4


def test_divergence_is_rejected_by_default_and_kept_only_on_explicit_request():
    rejected = fuse_depths(5.0, 12.0, FusionConfig(agreement_abs_m=0.5, agreement_rel=0.0))
    assert not rejected.valid and rejected.source is FusionSource.NONE
    assert np.isnan(rejected.depth_m)
    assert rejected.lidar_valid and rejected.zed_valid and rejected.agreement is False
    assert rejected.reason == "divergence_invalidated"

    kept = fuse_depths(
        5.0,
        12.0,
        FusionConfig(agreement_rel=0.0, divergence_policy=DivergencePolicy.KEEP_PRIMARY),
    )
    assert kept.source is FusionSource.LIDAR and kept.depth_m == 5.0
    assert kept.agreement is False and kept.reason == "divergence_kept_primary"


def test_fallback_and_single_source_flags():
    bad = DepthEstimate.invalid("sensor_unavailable")
    lidar_only = fuse_depths(7.0, bad)
    assert lidar_only.source is FusionSource.LIDAR and lidar_only.reason == "primary_unconfirmed"
    assert lidar_only.agreement is None and lidar_only.lidar_valid and not lidar_only.zed_valid

    zed_only = fuse_depths(None, 7.2)
    assert zed_only.source is FusionSource.ZED and zed_only.reason == "fallback_zed"
    assert not zed_only.lidar_valid and zed_only.zed_valid

    strict = fuse_depths(None, 7.2, FusionConfig(allow_fallback=False))
    assert not strict.valid and strict.reason == "primary_unavailable_no_fallback"

    lidar_fallback = fuse_depths(7.0, None, FusionConfig(primary=PrimarySensor.ZED))
    assert lidar_fallback.source is FusionSource.LIDAR and lidar_fallback.reason == "fallback_lidar"

    none = fuse_depths(None, np.nan)
    assert not none.valid and none.source is FusionSource.NONE
    assert none.reason == "no_valid_source"


def test_weighted_mode_is_experimental_and_requires_measured_variances():
    with pytest.raises(ValueError, match="não há variâncias padrão"):
        FusionConfig(strategy=FusionStrategy.WEIGHTED_EXPERIMENTAL)
    with pytest.raises(ValueError, match="variance_source"):
        FusionConfig(strategy="weighted_experimental", lidar_variance_m2=0.01, zed_variance_m2=0.03)
    with pytest.raises(ValueError, match="só são usadas"):
        FusionConfig(lidar_variance_m2=0.01, zed_variance_m2=0.03)       # ignorar em silêncio seria pior
    with pytest.raises(ValueError, match="positiva"):
        FusionConfig(
            strategy="weighted_experimental", lidar_variance_m2=0.0, zed_variance_m2=0.03, variance_source="x"
        )

    cfg = FusionConfig(
        strategy=FusionStrategy.WEIGHTED_EXPERIMENTAL,
        agreement_abs_m=0.5,
        agreement_rel=0.0,
        lidar_variance_m2=0.01,
        zed_variance_m2=0.03,
        variance_source="tests: valores ilustrativos",
    )
    result = fuse_depths(8.0, 8.4, cfg)
    assert result.valid and result.source is FusionSource.BOTH
    assert result.depth_m == pytest.approx(8.1)                 # inverso da variância: 0,75 / 0,25
    assert result.lidar_weight_used == pytest.approx(0.75)
    assert result.zed_weight_used == pytest.approx(0.25)
    assert result.reason == "agreement_weighted_experimental"
    assert result.strategy is FusionStrategy.WEIGHTED_EXPERIMENTAL

    divergent = fuse_depths(5.0, 12.0, cfg)                    # nem o modo ponderado faz média de divergentes
    assert not divergent.valid and divergent.reason == "divergence_invalidated"


def test_fusion_config_rejects_unknown_policies():
    for kwargs in ({"strategy": "mean"}, {"primary": "radar"}, {"divergence_policy": "prefer_lidar"}):
        with pytest.raises(ValueError):
            FusionConfig(**kwargs)
