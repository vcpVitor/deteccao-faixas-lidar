"""Testes do pacote ot128. Rodar: .venv/bin/python -m pytest -q tests/"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128 import protocol as P  # noqa: E402
from ot128.calibration import AngleCorrection, Firetimes, default_paths  # noqa: E402
from ot128.crc import crc32_mpeg2, crc32_mpeg2_rows  # noqa: E402
from ot128.decoder import DecodeConfig, check_crcs, fields_to_points, parse_fields, split_frames, stack_payloads  # noqa: E402

PATHS = default_paths(WS)
NEBULA = WS / "third_party/nebula/src/nebula_hesai/nebula_hesai/test_resources/decoder_ground_truth/ot128"
needs_nebula = pytest.mark.skipif(not NEBULA.exists(), reason="rode scripts/fetch_vendor_files.sh")


def test_crc_vectors():
    assert crc32_mpeg2(b"123456789") == 0x0376E6E7
    rows = np.frombuffer(b"123456789" * 3, np.uint8).reshape(3, 9)
    assert (crc32_mpeg2_rows(rows) == 0x0376E6E7).all()


def test_layout_sizes():
    assert P.layout_for_flags(0x07).size == 861          # manual: 861 bytes de payload
    assert P.layout_for_flags(0x07 | 0x10).size == 1117  # com Confidence: 1117
    lay = P.layout_for_flags(0x07)
    assert (lay.body, lay.functional_safety, lay.tail, lay.udp_sequence, lay.imu, lay.tail_crc) == (12, 788, 805, 831, 835, 857)


@pytest.mark.skipif(not PATHS["angle_design"].exists(), reason="rode scripts/fetch_vendor_files.sh")
def test_calibration_files():
    design = AngleCorrection.from_csv(PATHS["angle_design"])
    assert design.elevation_deg[0] == pytest.approx(14.985) and design.elevation_deg[-1] == pytest.approx(-24.765)
    ft = Firetimes.load(PATHS["firetimes_sdk"])
    assert set(ft.table_us) == {0, 2} and ft.table_us[0].shape == (4, 128) and ft.table_us[2].shape == (2, 128)
    assert ft.table_us[2][0, 0] == pytest.approx(46.645)


@pytest.fixture(scope="module")
def nebula_packets():
    from ot128 import rosbag
    return [p for _, _, p in rosbag.iter_packets(NEBULA / "1730271167765338806")]


@needs_nebula
def test_decoder_matches_nebula_ground_truth(nebula_packets):
    from scipy.spatial import cKDTree
    from ot128.io import load_pcd
    raw, lay, _ = stack_payloads(nebula_packets)
    assert all(v.all() for k, v in check_crcs(raw, lay).items() if k in ("body", "tail", "functional_safety"))
    cfg = DecodeConfig(angles=AngleCorrection.from_csv(PATHS["angle_nebula_unit"]), min_range=0.3, max_range=300.0,
                       dual_return_threshold=0.1)
    pts = fields_to_points(parse_fields(raw, lay), cfg)
    frame = [f for f in split_frames(pts, 0.0, pts.meta["rotation_sign"]) if f.complete][0].points
    gt = load_pcd(NEBULA / "1730271167863837186.pcd")
    G = np.stack([gt["x"], gt["y"], gt["z"]], 1)
    d, _ = cKDTree(frame.xyz()).query(G)
    assert len(frame) == len(G) == 72240
    assert (d < 1e-5).sum() >= 72239            # 1 ponto troca de quadro na fronteira do corte


@needs_nebula
def test_stream_equals_in_memory(nebula_packets):
    from ot128.stream import iter_frames
    cfg = DecodeConfig(angles=AngleCorrection.from_csv(PATHS["angle_nebula_unit"]), min_range=0.3, max_range=300.0,
                       dual_return_threshold=0.1)
    frames = list(iter_frames(((0, p) for p in nebula_packets), cfg))
    assert len(frames) == 1 and len(frames[0].points) == 72240


@needs_nebula
def test_pcap_roundtrip(tmp_path, nebula_packets):
    from ot128.pcap import PcapWriter, iter_udp
    f = tmp_path / "t.pcap"
    with PcapWriter(f) as w:
        for i, p in enumerate(nebula_packets[:500]):
            w.write_udp(p, 1_700_000_000_000_000_000 + i * 27_778)
    back = list(iter_udp(f, dst_port=2368))
    assert len(back) == 500 and back[123].payload == nebula_packets[123]
    assert back[1].ts_ns - back[0].ts_ns == 27_000          # resolução de µs do pcap clássico


@needs_nebula
def test_imu_from_pcap_dedupes_samples(tmp_path, nebula_packets):
    from ot128.pcap import PcapWriter
    from ot128.stream import imu_from_pcap
    f = tmp_path / "t.pcap"
    with PcapWriter(f) as w:
        for i, p in enumerate(nebula_packets[:900]):
            w.write_udp(p, 1_700_000_000_000_000_000 + i * 27_778)
    imu = imu_from_pcap(str(f), chunk=128)                    # blocos pequenos: a costura entre blocos também conta
    raw, lay, idx = stack_payloads(nebula_packets[:900])
    ref = parse_fields(raw, lay).imu
    novo = np.r_[True, np.diff(ref["timestamp_us"]) != 0]
    assert len(imu["imu_us"]) == novo.sum() > 0 and (np.diff(imu["imu_us"]) != 0).all()
    assert np.allclose(imu["gyro_dps"], ref["gyro_dps"][novo]) and imu["acc_g"].shape == (novo.sum(), 3)
    assert (np.diff(imu["host_ns"]) > 0).all()


def test_ptc_parsers_on_real_responses():
    from ot128.ptc import parse_inventory, parse_ptc_log_line, parse_status
    lines = (WS / "tests/fixtures/ptc_inventory_status.txt").read_text().splitlines()
    r = {x.cmd: x for x in map(parse_ptc_log_line, lines) if x}
    inv = parse_inventory(r[0x07].payload)
    assert inv["sensor_fw_version"] == "1.4.1t28" and inv["num_lasers"] == 128 and inv["mac"] == "EC:9F:0D:0C:44:8D"
    st = parse_status(r[0x09].payload)
    assert st["motor_speed_rpm"] == 600 and 20 < st["temperatures_c"]["bottom_board_T1"] < 90


def test_ptc_client_refuses_writes():
    from ot128.ptc import PtcClient
    with pytest.raises(PermissionError):
        PtcClient("127.0.0.1").query(0x21)   # 0x21 = SetNet (escrita)


def test_processing_synthetic_scene():
    from ot128.processing import boxes_from_labels, euclidean_clusters, segment_ground, above_ground_mask
    rng = np.random.default_rng(0)
    ground = np.column_stack([rng.uniform(-15, 15, 20000), rng.uniform(-15, 15, 20000), np.full(20000, -1.8)])
    ground[:, 2] += rng.normal(0, 0.01, len(ground))
    car = np.column_stack([rng.uniform(4, 8.5, 3000), rng.uniform(-1, 0.8, 3000), rng.uniform(-1.6, -0.3, 3000)])
    ped = np.column_stack([rng.uniform(-3.2, -2.8, 500), rng.uniform(5, 5.4, 500), rng.uniform(-1.7, 0.0, 500)])
    xyz = np.vstack([ground, car, ped])
    gm, model = segment_ground(xyz)
    assert model is not None and model.sensor_height == pytest.approx(1.8, abs=0.05) and model.normal[2] > 0.99
    obj = xyz[above_ground_mask(xyz, model, 0.15, 2.5)]
    lab = euclidean_clusters(obj, 0.5, 50)
    boxes = sorted(boxes_from_labels(obj, lab, model.normal), key=lambda b: -b.n_points)
    assert len(boxes) == 2
    assert boxes[0].size[0] == pytest.approx(4.5, abs=0.2) and boxes[0].size[1] == pytest.approx(1.8, abs=0.2)
