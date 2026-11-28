"""Testes sintéticos da cadeia de faixas: grade BEV, referencial da via, detector clássico, métricas e leitor ZIP."""
from __future__ import annotations

import io
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.lanes.bench import bench_lines, find_samples, fit_floor, floor_bev  # noqa: E402
from ot128.lanes.bev import (  # noqa: E402
    PANDAR128_GRID, BevGrid, RoadFrame, points_to_bev, rasterize, reflectivity_unit,
)
from ot128.lanes.classic import CandidateConfig, candidate_mask  # noqa: E402
from ot128.lanes.geometry import (  # noqa: E402
    CorridorConfig, FitConfig, LaneLine, fit_lines, mask_points, select_corridor,
)
from ot128.lanes.metrics import cell_counts, corridor_errors, iam_counts, prf  # noqa: E402
from ot128.lanes.pandar128 import (  # noqa: E402
    FileRangeReader, fetch_entry, group_frames, load_object_npz, read_central_directory, safe_relpath,
)


def test_pandar128_grid_matches_published_layout():
    # original_resolution [750, 1000], padding [[9, 9], [12, 12]], célula 4 cm, fov_x [0, 40], fov_y [-15, 15]
    assert PANDAR128_GRID.core_shape == (750, 1000)
    assert PANDAR128_GRID.shape == (768, 1024)
    meta = {"original_resolution": [750, 1000], "padding": [[9, 9], [12, 12]], "cell_size": 0.04,
            "fov_x": [0, 40], "fov_y": [-15, 15]}
    assert BevGrid.from_resolution_json(meta) == PANDAR128_GRID
    assert BevGrid.padded_to((0, 40), (-15, 15), 0.04) == PANDAR128_GRID


def test_grid_orientation_follows_authors_convention():
    g = PANDAR128_GRID
    # create_meshgrid.py: i = (y_max - y)/d, j = (x - x_min)/d, depois padding
    r, c, inside = g.cell_of(np.array([0.01, 39.99, 10.0]), np.array([14.99, -14.99, 0.0]))
    assert inside.all()
    assert (r[0], c[0]) == (9, 12)                       # canto esquerdo-próximo
    assert (r[1], c[1]) == (9 + 749, 12 + 999)           # canto direito-distante
    assert (r[2], c[2]) == (9 + 375, 12 + 250)
    x, y = g.to_metric(r, c)
    assert np.allclose(x, [0.02, 39.98, 10.02]) and np.allclose(y, [14.98, -14.98, -0.02])
    # bordas como no código dos autores: y = +15 entra (i = 0), y = −15 e x = 40 ficam fora
    _, _, inside = g.cell_of(np.array([-0.01, 40.0, 5.0, 5.0, 5.0]), np.array([0.0, 0.0, 15.0, 15.01, -15.0]))
    assert list(inside) == [False, False, True, False, False]


def test_rasterize_min_reproduces_dataset_and_other_reductions():
    g = BevGrid.padded_to((0, 1), (-0.5, 0.5), 0.1)
    x = np.array([0.55, 0.55, 0.55, 0.15])
    y = np.array([0.05, 0.05, 0.05, -0.45])
    v = np.array([0.3, 0.9, 0.5, 0.2])
    r, c, _ = g.cell_of(x, y)
    mn = rasterize(g, x, y, v, "min")
    assert mn[r[0], c[0]] == pytest.approx(0.3) and mn[r[3], c[3]] == pytest.approx(0.2)
    assert rasterize(g, x, y, v, "max")[r[0], c[0]] == pytest.approx(0.9)
    assert rasterize(g, x, y, v, "mean")[r[0], c[0]] == pytest.approx(1.7 / 3)
    cnt = rasterize(g, x, y, reduce="count")
    assert cnt[r[0], c[0]] == 3 and cnt.sum() == 4


def test_road_frame_level_and_tilted():
    rf = RoadFrame.level(1.05)
    # sensor: X direita, Y frente; via: x frente, y esquerda, z a partir do chão
    p = rf.apply(np.array([[1.0, 2.0, -1.05]]))[0]
    assert np.allclose(p, [2.0, -1.0, 0.0])
    rf90 = RoadFrame.level(1.0, forward_azimuth_deg=90.0)   # frente da via = +X do sensor
    assert np.allclose(rf90.apply(np.array([[3.0, 0.0, 0.0]]))[0], [3.0, 0.0, 1.0])
    # chão inclinado 2° em torno do eixo X do sensor: pontos do chão devem ir para z = 0
    a = np.radians(2.0)
    n = np.array([0.0, -np.sin(a), np.cos(a)])
    d = 1.0
    ground = np.array([[0.5, y, (-d + np.sin(a) * y) / np.cos(a)] for y in (1.0, 3.0, 6.0)])
    assert np.allclose(RoadFrame.from_ground(n, d).apply(ground)[:, 2], 0.0, atol=1e-9)


def _synthetic_lane_bev(seed=0):
    """Asfalto ~0,05 com ruído, pintura 0,6 (nível do Pandar128), duas linhas de 12 cm em y = ±1,75 m (esquerda tracejada) e uma curva leve."""
    rng = np.random.default_rng(seed)
    g = PANDAR128_GRID
    xs, ys = np.meshgrid(np.arange(4.0, 35.0, 0.04), np.arange(-6.0, 6.0, 0.04))
    xs, ys = xs.ravel(), ys.ravel()
    keep = rng.random(xs.size) < 0.5                         # retorno esparso
    xs, ys = xs[keep], ys[keep]
    curve = 0.002 * xs ** 2
    v = np.clip(0.05 + 0.01 * rng.standard_normal(xs.size), 0.004, None)
    right = np.abs(ys - (-1.75 + curve)) < 0.06
    left = (np.abs(ys - (1.75 + curve)) < 0.06) & ((xs % 9.0) < 3.0)
    v[right | left] = 0.6
    bev = rasterize(g, xs, ys, v, "min")
    label = rasterize(g, xs, ys, (right | left).astype(float), "max") > 0
    return g, bev, label


def test_classic_detector_finds_both_boundaries_and_corridor():
    g, bev, label = _synthetic_lane_bev()
    cand = candidate_mask(bev, g, CandidateConfig())
    tp, fp, fn = cell_counts(cand, label)
    assert prf(tp, fp, fn)[1] > 0.95              # candidatas: alta revocação; o ruído sai no estágio de linha
    lines = fit_lines(*mask_points(cand, g), FitConfig(), support=mask_points(bev > 0, g))
    assert len(lines) == 2                                   # tracejado unido numa linha só
    cor = select_corridor(lines, CorridorConfig())
    assert cor.status == "both" and cor.width == pytest.approx(3.5, abs=0.05)
    for x in (10.0, 15.0, 29.0):
        yl, yr = cor.bounds_at(x)
        assert yl == pytest.approx(1.75 + 0.002 * x * x, abs=0.05)
        assert yr == pytest.approx(-1.75 + 0.002 * x * x, abs=0.05)
    yl, yr = cor.bounds_at(6.0)            # o 1º traço da esquerda começa em 9 m: ali não há observação
    assert np.isnan(yl) and yr == pytest.approx(-1.75 + 0.072, abs=0.05)


def test_detector_reports_missing_evidence_instead_of_inventing():
    g = PANDAR128_GRID
    rng = np.random.default_rng(1)
    xs, ys = rng.uniform(4, 35, 20000), rng.uniform(-6, 6, 20000)
    bev = rasterize(g, xs, ys, np.full(xs.size, 0.05) + 0.01 * rng.standard_normal(xs.size), "min")
    lines = fit_lines(*mask_points(candidate_mask(bev, g), g), support=mask_points(bev > 0, g))
    assert lines == [] and select_corridor(lines).status == "none"
    # um lado só: o outro fica ausente, sem largura
    one = LaneLine.from_polyline(np.column_stack([np.linspace(4, 30, 30), np.full(30, -1.7)]))
    cor = select_corridor([one])
    assert cor.status == "right_only" and cor.width is None


def test_iam_counts_and_corridor_errors():
    gt = [np.column_stack([np.linspace(0, 20, 21), np.full(21, 1.75)])]
    assert iam_counts(gt, gt, step=1.0) == (21, 0, 0)
    shifted = [np.column_stack([np.linspace(0, 20, 21), np.full(21, 1.75 + 0.3)])]
    assert iam_counts(shifted, gt, step=1.0) == (0, 21, 21)
    half = [np.column_stack([np.linspace(0, 10, 11), np.full(11, 1.75)])]
    assert iam_counts(half, gt, step=1.0) == (11, 0, 10)
    gl = LaneLine.from_polyline(gt[0])
    gr = LaneLine.from_polyline(np.column_stack([np.linspace(0, 20, 21), np.full(21, -1.75)]))
    pl = LaneLine.from_polyline(np.column_stack([np.linspace(0, 12, 13), np.full(13, 1.85)]))
    cfg = CorridorConfig(x_ref=6.0)
    e = corridor_errors(select_corridor([pl, gr], cfg), select_corridor([gl, gr], cfg), stations=(5.0, 15.0))
    assert e.left[0] == pytest.approx(0.1) and np.isnan(e.left[1])        # previsão não chega a 15 m
    assert e.center[0] == pytest.approx(0.05) and e.right[1] == pytest.approx(0.0)
    assert e.gt_left.all() and list(e.pred_left) == [True, False]


def _zip_bytes(files: dict[str, bytes], force_zip64: bool) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            with zf.open(zipfile.ZipInfo(name), "w", force_zip64=force_zip64) as f:
                f.write(data)
    return buf.getvalue()


@pytest.mark.parametrize("force_zip64", [False, True])
def test_zip_reader_by_ranges(tmp_path, force_zip64):
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    npy = io.BytesIO()
    np.save(npy, arr)
    t = "Veh01_X_000"
    files = {f"test/{t}/{t}_segmentation_inputs/{t}_0.npy": npy.getvalue(),
             f"test/{t}/{t}_segmentation_targets/{t}_0.npy": npy.getvalue(),
             f"test/{t}/{t}_original_resolution.json": b"{}"}
    p = tmp_path / "t.zip"
    p.write_bytes(_zip_bytes(files, force_zip64))
    reader = FileRangeReader(p)
    entries = read_central_directory(reader)
    assert sorted(e.name for e in entries) == sorted(files)
    for e in entries:
        assert fetch_entry(reader, e) == files[e.name]
    fr = group_frames(entries)[("test", t)]
    assert list(fr["inputs"]) == [0] and fr["resolution"] is not None and fr["polylines"] is None


def test_safe_relpath_rejects_traversal():
    assert str(safe_relpath("test/a/b.npy")) == "test/a/b.npy"
    for bad in ("/etc/passwd", "../x", "a/../../x", "a\\b", "C:/x", "a//b", ""):
        with pytest.raises(ValueError):
            safe_relpath(bad)


class _Evil:
    def __reduce__(self):
        return (print, ("executou",))


def test_object_npz_loads_arrays_and_refuses_other_objects(tmp_path):
    good = np.empty(2, dtype=object)
    good[0], good[1] = np.zeros((2, 3)), np.ones((1, 3))
    np.savez(tmp_path / "good.npz", data=good)
    out = load_object_npz(tmp_path / "good.npz")["data"]
    assert out[0].shape == (2, 3) and out[1].sum() == 3
    evil = np.empty(1, dtype=object)
    evil[0] = _Evil()
    np.savez(tmp_path / "evil.npz", data=evil)
    with pytest.raises(pickle.UnpicklingError):
        load_object_npz(tmp_path / "evil.npz")


def test_reflectivity_unit_matches_pandar128_encoding():
    u = reflectivity_unit(np.array([6, 7, 77, 254, 255], dtype=np.uint8))
    assert u.dtype == np.float32
    assert u[0] == np.float32(np.float16(6 / 255)) and u[4] == 1.0
    assert np.allclose(u, np.array([6, 7, 77, 254, 255]) / 255, atol=5e-4)


def _bench_scene(seed, with_tape):
    """Sensor em pé a 1,05 m; mesa a 0,3 m abaixo perto da origem; piso escuro; fita clara em x 2,4–3,2, y 0,3."""
    rng = np.random.default_rng(seed)
    floor = np.column_stack([rng.uniform(-2, 2, 40000), rng.uniform(2.2, 3.4, 40000), np.full(40000, -1.05)])
    floor[:, 2] += 0.005 * rng.standard_normal(len(floor))
    desk = np.column_stack([rng.uniform(-0.8, 0.8, 60000), rng.uniform(-0.6, 1.2, 60000), np.full(60000, -0.30)])
    refl = np.concatenate([rng.integers(2, 8, len(floor)), rng.integers(10, 40, len(desk))]).astype(np.uint8)
    if with_tape:
        # sensor: X direita, Y frente → fita em y_via = +0,3 m fica em X = −0,3 m
        tape = (np.abs(floor[:, 0] + 0.3) < 0.025) & (floor[:, 1] > 2.4) & (floor[:, 1] < 3.2)
        refl[:len(floor)][tape] = 90
    return np.concatenate([floor, desk]), refl


def test_bench_floor_fit_ignores_desk_and_finds_tape():
    xyz_e, refl_e = _bench_scene(0, with_tape=False)
    xyz_s, refl_s = _bench_scene(1, with_tape=True)
    n, d, _ = fit_floor(xyz_e)
    assert d == pytest.approx(1.05, abs=0.01) and n[2] > 0.999      # o plano maior da mesa (0,3 m) é ignorado
    frame = RoadFrame.from_ground(n, d)
    blobs = find_samples(floor_bev(xyz_s, refl_s, frame, 1), floor_bev(xyz_e, refl_e, frame, 1))
    assert len(blobs) == 1
    b = blobs[0]
    assert 2.35 < b.x_m[0] < 2.5 and 3.1 < b.x_m[1] < 3.25
    assert 0.25 < b.y_m[0] and b.y_m[1] < 0.36
    assert b.refl_sample_p50 > 60 and b.ratio > 10


def test_corridor_extension_bridges_dash_gaps_and_is_flagged():
    seen = LaneLine.from_polyline(np.column_stack([np.linspace(13, 30, 18), np.full(18, 1.8)]))
    other = LaneLine.from_polyline(np.column_stack([np.linspace(4, 30, 27), np.full(27, -1.7)]))
    observed = select_corridor([seen, other], CorridorConfig())
    assert np.isnan(observed.bounds_at(5.0)[0])
    ext = select_corridor([seen, other], CorridorConfig(extend_m=8.0))
    yl, _ = ext.bounds_at(np.array([5.0, 4.0]))
    assert yl[0] == pytest.approx(1.8) and np.isnan(yl[1])           # 13 − 8 = 5 m: além disso, nada
    assert list(ext.extrapolated_at(np.array([5.0, 20.0]))[0]) == [True, False]


def test_points_to_bev_matches_dataset_encoding():
    # OT128 em pé a 1,8 m: ponto 10 m à frente (Y do sensor) e 1 m à direita (X), no chão, refletividade 153
    xyz = np.array([[1.0, 10.0, -1.8], [1.0, 10.0, -1.8], [1.0, 10.0, 0.5]])
    refl = np.array([153, 200, 30], dtype=np.uint8)
    bev, cnt = points_to_bev(xyz, refl, RoadFrame.level(1.8))
    r, c, _ = PANDAR128_GRID.cell_of(np.array([10.0]), np.array([-1.0]))
    assert cnt[r[0], c[0]] == 3 and bev[r[0], c[0]] == reflectivity_unit(np.array([30]))[0]   # menor valor
    bev_g, cnt_g = points_to_bev(xyz, refl, RoadFrame.level(1.8), z_band=(-0.1, 0.1))
    assert cnt_g[r[0], c[0]] == 2 and bev_g[r[0], c[0]] == reflectivity_unit(np.array([153]))[0]



def test_bench_minilane_detected_and_empty_floor_gives_nothing():
    """Minipista: duas fitas de 5 cm, 0,6 m de largura, de 2,3 a 3,2 m, no piso escuro (bytes 2–8)."""
    rng = np.random.default_rng(3)
    n = 120000
    floor = np.column_stack([rng.uniform(-1.5, 1.5, n), rng.uniform(2.2, 3.4, n), np.full(n, -1.05)])
    refl = rng.integers(2, 9, n).astype(np.uint8)
    frame = RoadFrame.level(1.05)
    empty = floor_bev(floor, refl, frame, 1)
    _, lines, cor = bench_lines(empty)
    assert lines == [] and cor.status == "none"
    on_tape = (np.abs(np.abs(floor[:, 0]) - 0.3) < 0.025) & (floor[:, 1] > 2.3) & (floor[:, 1] < 3.2)
    refl2 = refl.copy()
    refl2[on_tape] = 60
    _, lines, cor = bench_lines(floor_bev(floor, refl2, frame, 1))
    assert len(lines) == 2 and cor.status == "both"
    assert cor.width == pytest.approx(0.6, abs=0.03)
    assert lines[0].x_min < 2.4 and lines[0].x_max > 3.1


def test_track_lane_pairing_and_vpe_offset():
    from ot128.lanes.field import object_in_lane, track_lanes
    # pista vista do teto: faixa de 1,0 m com centro em y = −6 m, e uma linha solta mais longe
    a = LaneLine.from_polyline(np.column_stack([np.linspace(5, 15, 21), np.full(21, -5.5)]))
    b = LaneLine.from_polyline(np.column_stack([np.linspace(6, 14, 17), np.full(17, -6.5)]))
    c = LaneLine.from_polyline(np.column_stack([np.linspace(5, 15, 21), np.full(21, -9.0)]))
    lanes = track_lanes([a, b, c])
    assert len(lanes) == 1 and lanes[0].width == pytest.approx(1.0) and lanes[0].left is a
    assert (lanes[0].x_min, lanes[0].x_max) == (6.0, 14.0)
    # VPE de 0,4 × 0,6 m a 10 cm à esquerda do centro: lado próximo do sensor (y maior) mais denso que o teto
    rng = np.random.default_rng(0)
    top = np.column_stack([rng.uniform(9.7, 10.3, 200), rng.uniform(-6.1, -5.7, 200), np.full(200, 0.3)])
    side = np.column_stack([rng.uniform(9.7, 10.3, 600), np.full(600, -5.7), rng.uniform(0.1, 0.3, 600)])
    obj = object_in_lane(np.concatenate([top, side]), lanes[0])
    assert obj is not None and obj.offset == pytest.approx(0.1, abs=0.02)
    assert object_in_lane(np.column_stack([np.full(50, 10.0), np.full(50, -8.0), np.full(50, 0.3)]), lanes[0]) is None


def test_offset_lag_and_agreement_for_study_two():
    from ot128.lanes.offset import agreement, estimate_lag, lateral_offset
    # corredor: limite esquerdo em y = +1,5 e direito em y = −2,1 → centro em −0,3 → carro 0,3 m à esquerda do centro
    esq = LaneLine.from_polyline(np.column_stack([np.linspace(4, 30, 27), np.full(27, 1.5)]))
    dir_ = LaneLine.from_polyline(np.column_stack([np.linspace(4, 30, 27), np.full(27, -2.1)]))
    cor = select_corridor([esq, dir_], CorridorConfig(extend_m=8.0))
    assert lateral_offset(cor, 1.0) == pytest.approx(0.3)
    assert np.isnan(lateral_offset(cor, -10.0))
    # câmera atrasada em 0,30 s e com viés de 2 cm: o atraso é recuperado e o viés aparece na concordância
    t = np.arange(0, 60, 0.1)
    lidar = 0.4 * np.sin(2 * np.pi * t / 7.0)
    cam_t = np.arange(0, 60, 0.05)
    cam = 0.4 * np.sin(2 * np.pi * (cam_t - 0.30) / 7.0) + 0.02
    lag, r, n = estimate_lag(t, lidar, cam_t, cam, max_lag=1.0)
    assert lag == pytest.approx(-0.30, abs=0.011) and r > 0.99 and n > 300
    g = agreement(lidar, np.interp(t, cam_t + lag, cam, left=np.nan, right=np.nan))
    assert g["vies_m"] == pytest.approx(-0.02, abs=0.005) and g["ate_0.10m"] == 1.0


def _script(name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, WS / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_tune_row_and_frame_columns_follow_summarize():
    from types import SimpleNamespace
    ev = _script("lane_eval_pandar128")
    esq = LaneLine.from_polyline(np.column_stack([np.linspace(4, 30, 27), np.full(27, 1.6)]))
    dir_ = LaneLine.from_polyline(np.column_stack([np.linspace(4, 30, 27), np.full(27, -1.9)]))
    gt = select_corridor([esq, dir_], CorridorConfig())
    perto = select_corridor([esq, LaneLine.from_polyline(np.column_stack([np.linspace(4, 30, 27),
                                                                          np.full(27, -1.8)]))], CorridorConfig())
    vazio = select_corridor([], CorridorConfig())
    rows = [{"cell": (5, 1, 1), "iam": (5, 1, 1), "cor": corridor_errors(p, gt, ev.STATIONS),
             "pred_status": p.status, "gt_status": gt.status, "t_mask_ms": 1.0, "t_fit_ms": 1.0}
            for p in (perto, vazio)]
    s = ev.summarize(rows)
    r = ev.tune_row({"k_mad": 2.0}, s)          # o --tune lia uma chave que summarize não produz mais
    assert r["center_sucesso@10m"] == s["corridor"]["10m"]["center"]["sucesso_conjunto"] == 0.5
    fr = SimpleNamespace(split="test", trace="T", k=3)
    linha = ev.frame_row(fr, rows[0])
    cols = ev.frame_columns()
    assert len(linha) == len(cols)
    d = dict(zip(cols, linha))
    assert d["gt_left_10m"] == 1 and d["err_left_10m"] == "0.000" and d["err_right_10m"] == "0.100"
    assert ev.frame_row(fr, rows[1])[cols.index("err_left_10m")] == ""        # sem previsão: célula vazia


def test_provenance_flags_uncommitted_changes(tmp_path):
    import subprocess
    from ot128.provenance import code_digest, git_state, provenance
    assert git_state(tmp_path)["commit"] == ""                                 # fora de um repositório
    git = ["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(git + ["init", "-q"], check=True)
    (tmp_path / "a.py").write_text("x = 1\n")
    subprocess.run(git + ["add", "a.py"], check=True)
    subprocess.run(git + ["commit", "-qm", "a"], check=True)
    limpo = provenance(tmp_path, ("*.py",))
    assert limpo["commit"] and limpo["arvore_suja"] is False and limpo["diff_sha256"] == ""
    (tmp_path / "a.py").write_text("x = 2\n")
    sujo = provenance(tmp_path, ("*.py",))
    assert sujo["commit"] == limpo["commit"] and sujo["arvore_suja"] and len(sujo["diff_sha256"]) == 64
    assert sujo["codigo_sha256"] != limpo["codigo_sha256"]
    (tmp_path / "novo.txt").write_text("não rastreado não suja a árvore")
    (tmp_path / "a.py").write_text("x = 1\n")
    assert git_state(tmp_path)["arvore_suja"] is False
    assert code_digest(tmp_path, ("*.py",)) == limpo["codigo_sha256"]
    (tmp_path / "b.py").write_text("y = 1\n")                                  # código novo, ainda sem commit
    novo = provenance(tmp_path, ("*.py",))
    assert novo["arvore_suja"] and novo["nao_rastreados"] == ["b.py"]


def test_paired_bootstrap_intervals():
    from ot128.lanes.bootstrap import bootstrap_ci, f1_from_counts, joint_success, resample
    assert f1_from_counts([3, 1], [1, 0], [0, 1]) == pytest.approx(2 * 4 / (2 * 4 + 1 + 1))
    assert np.isnan(f1_from_counts([0], [0], [0]))
    gl, gr = np.array([1, 1, 1, 0], bool), np.array([1, 1, 0, 1], bool)
    assert joint_success(gl, gr, [0.1, 0.3, 0.0, 0.0], [0.1, np.nan, 0.0, 0.0]) == 0.5
    groups = np.repeat(["a", "b", "c"], [10, 7, 5])
    rng = np.random.default_rng(1)
    idx = resample(groups, rng, "blocos", block=3)
    assert len(idx) == len(groups) and all((groups[idx] == g).sum() == (groups == g).sum() for g in "abc")
    idx = resample(groups, rng, "grupo")
    assert all(np.isin(np.flatnonzero(groups == g), idx).all() for g in set(groups[idx]))
    # dois métodos nos mesmos quadros: um 0,1 melhor em todo quadro → a diferença pareada tem IC estreito em 0,1
    rng = np.random.default_rng(2)
    base = rng.uniform(0.4, 0.8, len(groups))
    p, lo, hi = bootstrap_ci(lambda i: np.array([np.mean(base[i] + 0.1) - np.mean(base[i])]), groups, 200, "blocos")
    assert p[0] == pytest.approx(0.1) and lo[0] == pytest.approx(0.1) and hi[0] == pytest.approx(0.1)
    p, lo, hi = bootstrap_ci(lambda i: np.array([np.mean(base[i])]), groups, 500, "grupo")
    assert lo[0] < p[0] < hi[0]


def test_offset_helpers_gaps_and_bins():
    from ot128.lanes.offset import bin_mean, interp_gaps
    y = interp_gaps([0.5, 1.5, 5.0, 9.0], [0, 1, 2, 8], [0, 1, 2, 8], max_gap=1.0)
    assert y[0] == pytest.approx(0.5) and y[1] == pytest.approx(1.5) and np.isnan(y[2]) and np.isnan(y[3])
    assert interp_gaps([5.0], [0, 1, 2, 8], [0, 1, 2, 8])[0] == pytest.approx(5.0)       # sem limite: interpola
    tb, yb = bin_mean([0.0, 0.01, 0.025, 0.03, 0.09], [1, 3, 5, 7, 9], 0.02)
    assert np.allclose(tb, [0.01, 0.03, 0.09]) and np.allclose(yb, [2, 6, 9])


def test_offset_compare_syncs_by_yaw_rate(tmp_path):
    import csv as _csv
    import json as _json
    cmp_ = _script("lane_offset_compare")
    rng = np.random.default_rng(0)
    T0 = 1_792_000_000.0

    def off(t):                                    # carro oscilando na faixa
        return 0.3 * np.sin(2 * np.pi * t / 9.0)

    def yaw(t):                                    # °/s, independente do offset
        return 5 * np.sin(2 * np.pi * t / 13.0) + 2 * np.sin(2 * np.pi * t / 4.7)

    t = np.arange(0, 120, 0.1)
    with open(tmp_path / "quadros.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["t_s", "host_s", "classico_offset_m", "razao_offset_m", "rede_offset_m"])
        for ti in t:
            w.writerow([f"{ti:.3f}", f"{T0 + ti:.6f}", f"{off(ti) + 0.03:.4f}", f"{off(ti):.4f}",
                        f"{off(ti) + rng.normal(0, 0.005):.4f}"])
    ti = np.arange(0, 120, 0.01)
    with open(tmp_path / "imu.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["host_s", "gz_dps"])
        for v in ti:
            w.writerow([f"{T0 + v:.6f}", f"{yaw(v) + rng.normal(0, 0.3):.4f}"])
    # câmera: relógio próprio 0,25 s adiantado, offset em cm, yaw em rad/s com o sinal trocado, 3 s sem confiança
    tau = np.arange(0, 120, 0.05)
    with open(tmp_path / "camera.csv", "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["tempo_s", "offset_cm", "yaw", "qual"])
        for v in tau:
            w.writerow([f"{T0 + v + 0.25:.6f}", f"{100 * off(v):.3f}", f"{-np.radians(yaw(v)):.6f}",
                        0 if 60 <= v < 63 else 3])
    out = tmp_path / "saida"
    cmp_.main(["--lidar", str(tmp_path / "quadros.csv"), "--imu", str(tmp_path / "imu.csv"),
               "--camera", str(tmp_path / "camera.csv"), "--cam-offset", "offset_cm", "--cam-escala", "0.01",
               "--cam-yaw", "yaw", "--cam-yaw-escala", "57.2958", "--cam-qualidade", "qual",
               "--cam-qualidade-min", "2", "--trecho-atraso", "0:30", "--out", str(out)])
    r = _json.load(open(out / "resumo.json"))
    assert r["sincronia"] == "yaw" and r["sinal_yaw_camera"] == -1.0
    assert r["atraso_estimado_s"] == pytest.approx(-0.25, abs=0.015) and r["correlacao"] > 0.95
    assert r["quadros_na_concordancia"] == int((t > 30).sum())                         # calibração fica de fora
    c = r["concordancia_com_camera"]
    assert abs(c["rede"]["vies_m"]) < 0.005 and c["classico"]["vies_m"] == pytest.approx(0.03, abs=0.005)
    assert c["razao"]["n"] > 0 and r["lidar_responde_camera_nao"]["rede"] >= 25                # a lacuna de 3 s
    assert r["disponibilidade"]["camera"] < 1.0 and "aviso" not in r
