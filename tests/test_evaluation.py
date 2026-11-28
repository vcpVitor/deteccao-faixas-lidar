"""Testes do avaliador offline, sem ROS ou pandas."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.evaluation import (  # noqa: E402
    CSV_FIELDS,
    ObjectDepthRecord,
    compute_depth_metrics,
    compute_temporal_metrics,
    read_records_csv,
    write_records_csv,
)
from ot128.fusion import FusionSource  # noqa: E402


def _record(object_id: int, **changes) -> ObjectDepthRecord:
    values = {
        "timestamp_ns": 1_700_000_000_000_000_000 + object_id,
        "object_id": object_id,
        "class_name": "car",
        "detection_confidence": 0.9,
    }
    values.update(changes)
    return ObjectDepthRecord(**values)


def test_csv_roundtrip_has_fixed_reproducible_schema(tmp_path: Path):
    records = [
        _record(
            1,
            class_name="car, sedan",
            detection_confidence=0.8123456789012345,
            lidar_depth_m=8.0,
            stereo_depth_m=8.4,
            fused_depth_m=8.1,
            lidar_inlier_count=7,
            stereo_valid_pixel_count=31,
            sync_delta_ms=-12.5,
            lidar_valid=True,
            stereo_valid=True,
            fused_valid=True,
            fusion_source=FusionSource.BOTH,
            fusion_reason="agreement_weighted_experimental",
            ground_truth_m=8.2,
            # A ordem de insercao nao deve alterar os bytes do CSV.
            stage_timings_ms={"projection": 1.25, "yolo": 4.5},
        ),
        _record(
            2,
            class_name="pedestre ç",
            lidar_depth_m=6.0,
            fused_depth_m=6.0,
            lidar_inlier_count=3,
            sync_delta_ms=np.nan,
            lidar_valid=True,
            fused_valid=True,
            fusion_source="lidar",
            fusion_reason="primary_unconfirmed",
            ground_truth_m=None,
        ),
    ]
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"

    write_records_csv(first, records)
    write_records_csv(second, records)

    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8").splitlines()[0] == ",".join(CSV_FIELDS)
    loaded = read_records_csv(first)
    assert len(loaded) == 2
    assert loaded[0].timestamp_ns == records[0].timestamp_ns
    assert loaded[0].class_name == "car, sedan"
    assert loaded[0].detection_confidence == records[0].detection_confidence
    assert loaded[0].fusion_source is FusionSource.BOTH
    assert dict(loaded[0].stage_timings_ms or {}) == {"projection": 1.25, "yolo": 4.5}
    assert loaded[1].class_name == "pedestre ç"
    assert loaded[1].fusion_source is FusionSource.LIDAR
    assert loaded[1].fusion_reason == "primary_unconfirmed"     # corroborado ou nao fica no CSV
    assert loaded[0].fusion_reason == "agreement_weighted_experimental"
    assert loaded[1].ground_truth_m is None
    assert np.isnan(loaded[1].stereo_depth_m)
    assert np.isnan(loaded[1].sync_delta_ms)

    incompatible = tmp_path / "incompatible.csv"
    incompatible.write_text("object_id,timestamp_ns\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="schema CSV incompativel"):
        read_records_csv(incompatible)


def test_invalid_depths_and_fusion_fallback_are_consistent_without_overcoupling():
    fallback = _record(
        1,
        lidar_depth_m=7.0,
        fused_depth_m=7.0,
        lidar_valid=True,
        fused_valid=True,
        fusion_source="LIDAR",
    )
    assert fallback.fusion_source is FusionSource.LIDAR
    assert fallback.zed_depth_m != fallback.zed_depth_m  # NaN
    assert not fallback.zed_valid

    # Duas entradas validas podem resultar em NONE por uma politica que invalida
    # divergencias. Isso e coerente e nao deve ser acoplado a fuse_depths().
    invalidated_divergence = _record(
        2,
        lidar_depth_m=5.0,
        stereo_depth_m=12.0,
        lidar_valid=True,
        stereo_valid=True,
        fused_valid=False,
        fused_depth_m=np.nan,
        fusion_source="NONE",
    )
    assert invalidated_divergence.fusion_source is FusionSource.NONE

    with pytest.raises(ValueError, match="invalido deve ser NaN"):
        _record(3, lidar_depth_m=5.0, lidar_valid=False)
    with pytest.raises(ValueError, match="valido deve ser finito e positivo"):
        _record(3, lidar_depth_m=np.nan, lidar_valid=True)
    with pytest.raises(ValueError, match="fusion_source=LIDAR"):
        _record(3, fused_depth_m=5.0, fused_valid=True, fusion_source="LIDAR")
    with pytest.raises(ValueError, match="fused_valid e fusion_source"):
        _record(3, fused_depth_m=np.nan, fused_valid=False, fusion_source="ZED")
    with pytest.raises(ValueError, match="tempos por estagio"):
        _record(3, stage_timings_ms={"yolo": -0.1})


def _metric_records() -> list[ObjectDepthRecord]:
    return [
        _record(
            1,
            lidar_depth_m=8.0,
            stereo_depth_m=11.0,
            fused_depth_m=10.0,
            lidar_valid=True,
            stereo_valid=True,
            fused_valid=True,
            fusion_source="BOTH",
            ground_truth_m=10.0,
            sync_delta_ms=-10.0,
            stage_timings_ms={"yolo": 2.0, "projection": 1.0},
        ),
        _record(
            2,
            lidar_depth_m=22.0,
            fused_depth_m=22.0,
            lidar_valid=True,
            fused_valid=True,
            fusion_source="LIDAR",
            ground_truth_m=20.0,
            sync_delta_ms=20.0,
            stage_timings_ms={"yolo": 4.0},
        ),
        _record(
            3,
            lidar_depth_m=5.0,
            lidar_valid=True,
            fusion_source="NONE",
            ground_truth_m=np.inf,
            sync_delta_ms=np.nan,
            stage_timings_ms={"projection": 3.0},
        ),
        _record(
            4,
            stereo_depth_m=7.0,
            fused_depth_m=7.0,
            stereo_valid=True,
            fused_valid=True,
            fusion_source="STEREO",
            ground_truth_m=-1.0,
            sync_delta_ms=40.0,
        ),
    ]


def test_source_metrics_separate_availability_from_exact_ground_truth_errors():
    metrics = compute_depth_metrics(_metric_records())

    lidar = metrics["lidar"]
    assert lidar.total_eligible == 4
    assert lidar.valid_count == 3
    assert lidar.availability == pytest.approx(0.75)
    assert lidar.ground_truth_count == 2
    assert lidar.mae_m == pytest.approx(2.0)
    assert lidar.rmse_m == pytest.approx(2.0)
    assert lidar.median_relative_error == pytest.approx(0.15)
    assert lidar.median_relative_error_pct == pytest.approx(15.0)

    stereo = metrics["stereo"]
    assert stereo.valid_count == 2
    assert stereo.availability == pytest.approx(0.5)
    assert stereo.ground_truth_count == 1
    assert stereo.mae_m == pytest.approx(1.0)
    assert stereo.rmse_m == pytest.approx(1.0)
    assert stereo.median_relative_error == pytest.approx(0.1)

    fused = metrics["fused"]
    assert fused.valid_count == 3
    assert fused.availability == pytest.approx(0.75)
    assert fused.ground_truth_count == 2
    assert fused.mae_m == pytest.approx(1.0)
    assert fused.rmse_m == pytest.approx(np.sqrt(2.0))
    assert fused.median_relative_error == pytest.approx(0.05)


def test_temporal_pairing_and_stage_metrics_are_exact():
    metrics = compute_temporal_metrics(
        _metric_records(), pairing_tolerance_ms=25.0
    )

    assert metrics.total_eligible == 4
    assert metrics.paired_count == 3
    assert metrics.pairing_rate == pytest.approx(0.75)
    assert metrics.mean_sync_delta_ms == pytest.approx(50.0 / 3.0)
    assert metrics.mean_abs_sync_delta_ms == pytest.approx(70.0 / 3.0)
    assert metrics.median_abs_sync_delta_ms == pytest.approx(20.0)
    assert metrics.p95_abs_sync_delta_ms == pytest.approx(38.0)
    assert metrics.max_abs_sync_delta_ms == pytest.approx(40.0)
    assert metrics.within_tolerance_count == 2
    assert metrics.within_tolerance_rate == pytest.approx(0.5)

    yolo = metrics.stage_timings["yolo"]
    assert yolo.count == 2
    assert yolo.mean_ms == pytest.approx(3.0)
    assert yolo.median_ms == pytest.approx(3.0)
    assert yolo.p95_ms == pytest.approx(3.9)
    assert yolo.max_ms == pytest.approx(4.0)
    projection = metrics.stage_timings["projection"]
    assert projection.count == 2
    assert projection.mean_ms == pytest.approx(2.0)


def test_empty_metrics_are_defined_without_division_by_zero():
    depth = compute_depth_metrics([])
    assert depth["lidar"].total_eligible == 0
    assert depth["lidar"].valid_count == 0
    assert np.isnan(depth["lidar"].availability)
    assert np.isnan(depth["lidar"].mae_m)

    temporal = compute_temporal_metrics([])
    assert temporal.paired_count == 0
    assert np.isnan(temporal.pairing_rate)
    assert temporal.within_tolerance_count is None
    assert np.isnan(temporal.median_abs_sync_delta_ms)
    assert dict(temporal.stage_timings) == {}
