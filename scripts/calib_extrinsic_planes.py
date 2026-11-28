#!/usr/bin/env python3
"""Calibração extrínseca ZED 2i ↔ OT128 por planos: uma placa parada em várias poses, vista pelos dois.

ESTADO (14/10/2026): a 1ª gravação NÃO convergiu — ver docs/calibracao-extrinseca.md (cena com outra
pessoa, placa pequena junto ao corpo). O pipeline roda de ponta a ponta; falta uma gravação limpa.

Cada pose dá o plano da placa no frame do LiDAR (``n_L·x = d_L``) e no frame óptico esquerdo da ZED
(``n_C·x = d_C``). Com ``x_C = R·x_L + t`` (``T_camera_lidar``): ``n_C = R·n_L`` e ``n_C·t = d_C − d_L``.
A rotação sai de Kabsch nas normais, a translação de mínimos quadrados, e o resultado é refinado pela
distância ponto-plano dos pontos da placa dos dois sensores. Exige ≥ 3 poses com normais não paralelas.

Etapas:
  prepare (Windows, venv da ZED; lê o PCAP e o SVO2 no disco local):
    1. ``zed_depth_grid.py`` já rodado na sessão (grade 16×9) → detecta trechos parados;
    2. exporta profundidade + RGB do meio de cada trecho (``zed_export.py``);
    3. decodifica as voltas do OT128 dos mesmos instantes (tempo do sensor → host; ZED − 120 ms).
  solve (WSL, com scipy): segmenta a placa (mais perto que o fundo; RANSAC; a mais próxima), resolve,
    refina, estima a incerteza deixando uma pose de fora e projeta o LiDAR na imagem para conferência.

Uso:
  C:\\ot128\\venv-zed\\Scripts\\python.exe scripts\\calib_extrinsic_planes.py prepare C:\\ot128\\sessions\\<sessão>
  .venv/bin/python scripts/calib_extrinsic_planes.py solve /mnt/c/ot128/sessions/<sessão>
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
UNIT_CAL = WS / "config/calibration/OT128_OT3CCE53913CCE55_angle_correction.csv"
ZED_MINUS_LIDAR_NS = 120_000_000      # docs/tempo-zed-ot128.md §4 (±20 ms; irrelevante com a placa parada)


# --------------------------------------------------------------------------- prepare (Windows)

def static_intervals(image_ns: np.ndarray, grid: np.ndarray, factor: float, min_s: float, lag: int = 3) -> list[tuple[int, int]]:
    """Trechos parados (índices de quadro [início, fim)) medidos só onde há atividade.

    A pessoa e a placa ocupam poucas células; a grade inteira é dominada pelo ruído da profundidade
    (~1 cm por quadro, 14/10). Usa as 15 % células de maior variação ao longo do tempo e a diferença
    para ``lag`` quadros antes; parado = abaixo de ``factor`` × piso de ruído (percentil 20).
    """
    flat = grid.reshape(len(grid), -1)
    with np.errstate(all="ignore"):
        sd = np.nanstd(flat, axis=0)
        active = np.nan_to_num(sd) >= np.nanpercentile(sd, 85)
        d = np.abs(flat[lag:, active] - flat[:-lag, active])
        motion = np.r_[np.full(lag, np.nan), np.nanmedian(d, axis=1)]
        floor = np.nanpercentile(motion, 20)
    still = np.nan_to_num(motion, nan=np.inf) < factor * floor
    out, i = [], 0
    while i < len(still):
        if still[i]:
            j = i
            while j < len(still) and still[j]:
                j += 1
            if (image_ns[j - 1] - image_ns[i]) / 1e9 >= min_s:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def prepare(session: Path, factor: float, min_s: float) -> int:
    from ot128.calibration import AngleCorrection, Firetimes, default_paths
    from ot128.decoder import DecodeConfig, fields_to_points, parse_fields, stack_payloads
    from ot128.pcap import iter_udp
    from ot128.sync import fit_clock_model

    zdir = next((session / "zed").glob("*/capture.svo2")).parent
    g = np.load(zdir / "capture_grid.npz")
    image_ns, grid = g["image_ns"], g["z_median"]
    iv = static_intervals(image_ns, grid, factor, min_s)
    print(f"{len(iv)} trechos parados: " + ", ".join(f"{(image_ns[a] - image_ns[0]) / 1e9:.1f}–{(image_ns[b - 1] - image_ns[0]) / 1e9:.1f} s" for a, b in iv))
    if len(iv) < 3:
        print("menos de 3 poses paradas: não dá para calibrar", file=sys.stderr)
        return 2
    frames = []
    for a, b in iv:
        m = (a + b) // 2
        frames.append([max(a, m - 3), m, min(b - 1, m + 3)])
    calib = session / "calib"
    calib.mkdir(exist_ok=True)
    spec = ",".join(str(f) for fr in frames for f in fr)
    wanted = {int(f) for fr in frames for f in fr}
    done = False
    for prev in sorted(calib.glob("*_zed/frames.csv")):          # reaproveita uma exportação já completa
        with prev.open(encoding="utf-8") as fh:
            if wanted <= {int(r["svo_position"]) for r in csv.DictReader(fh)}:
                done = True
    if not done:
        subprocess.run([sys.executable, str(WS / "windows" / "zed_capture" / "zed_export.py"), str(zdir / "capture.svo2"),
                        "--what", "rgb,depth", "--frames", spec, "--out-root", str(calib), "--label", "zed"], check=True)

    # OT128: ~0,3 s (3 voltas) no meio de cada trecho bastam (cena parada). Guarda só os pacotes dessas
    # janelas (pelo instante de leitura, com folga) e decodifica uma pose por vez: 22 poses × 3 voltas
    # inteiras não caberiam na memória como nuvens completas.
    half = 150_000_000
    centers = np.array([(image_ns[a] + image_ns[b - 1]) // 2 - ZED_MINUS_LIDAR_NS for a, b in iv])
    slack = 120_000_000
    sens_all, host_all = [], []
    per_pose: list[list[bytes]] = [[] for _ in iv]
    buf, stamps = [], []

    def flush():
        from ot128 import protocol as P
        from ot128.decoder import _utc_to_ns
        raw, lay, idx = stack_payloads(buf)
        tail = lay.tail
        dt = raw[:, tail + P.TAIL_DATETIME: tail + P.TAIL_DATETIME + 6]
        o = tail + P.TAIL_UTC_FRACTION_US
        frac = (raw[:, o].astype(np.uint32) | (raw[:, o + 1].astype(np.uint32) << 8)
                | (raw[:, o + 2].astype(np.uint32) << 16) | (raw[:, o + 3].astype(np.uint32) << 24))
        sens_all.append(_utc_to_ns(dt, frac))
        h = np.asarray(stamps, np.int64)[idx]
        host_all.append(h)
        for k, c in enumerate(centers):
            sel = np.flatnonzero((h >= c - half - slack) & (h <= c + half + slack))
            per_pose[k].extend(buf[int(idx[j])] for j in sel)

    for r in iter_udp(session / "ot128" / "ot128.pcap", dst_port=2368):
        buf.append(r.payload); stamps.append(r.ts_ns)
        if len(buf) >= 100_000:
            flush(); buf, stamps = [], []
    if buf:
        flush()
    model = fit_clock_model(np.concatenate(sens_all), np.concatenate(host_all), reference="host Windows")
    cfg = DecodeConfig(angles=AngleCorrection.from_csv(UNIT_CAL), firetimes=Firetimes.load(default_paths(WS)["firetimes_sdk"]),
                       min_range=0.3, max_range=4.5, dual_return_threshold=0.1)
    out = {"zed_frames": np.array(frames), "intervals_ns": np.array([(image_ns[a], image_ns[b - 1]) for a, b in iv]),
           "clock_drift_ppm": model.drift_ppm, "clock_residual_p99_ns": model.residual_p99_ns}
    for k, c in enumerate(centers):
        raw, lay, _ = stack_payloads(per_pose[k])
        pts = fields_to_points(parse_fields(raw, lay), cfg)
        t = pts.timestamp_ns.astype(np.int64)
        t_host = t + model.offset_ns + np.rint((t - model.epoch_ns) * model.drift_ppm * 1e-6).astype(np.int64)
        m = (t_host >= c - half) & (t_host <= c + half)
        out[f"lidar_xyz_{k}"] = pts.xyz()[m].astype(np.float32)
        out[f"lidar_ring_{k}"] = pts.ring[m].astype(np.int16)
        out[f"lidar_az_{k}"] = pts.azimuth[m].astype(np.float32)
        print(f"pose {k}: {m.sum()} pontos do LiDAR (<= 4,5 m) em 0,3 s; quadros da ZED {frames[k]}")
        per_pose[k] = []
    np.savez_compressed(calib / "poses.npz", **out)
    print(f"-> {calib / 'poses.npz'}")
    return 0


# --------------------------------------------------------------------------- solve (WSL)

def fit_plane(p: np.ndarray) -> tuple[np.ndarray, float]:
    """Plano por SVD: normal unitária n e d com n·x = d, n orientada para longe do sensor (d > 0)."""
    c = p.mean(0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][-1]
    d = float(n @ c)
    return (n, d) if d > 0 else (-n, -d)


def ransac_planes(p: np.ndarray, thr: float, min_inliers: int, max_planes: int = 4, iters: int = 400, seed: int = 0):
    """Até ``max_planes`` planos, maior primeiro; cada um restrito ao maior grupo conexo (raio 4 cm)."""
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    rng = np.random.default_rng(seed)
    rest, planes = p, []
    for _ in range(max_planes):
        if len(rest) < min_inliers:
            break
        best = None
        for _ in range(iters):
            s = rest[rng.choice(len(rest), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            inl = np.abs((rest - s[0]) @ n) < thr
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < min_inliers:
            break
        q = rest[best]
        pairs = cKDTree(q).query_pairs(0.04, output_type="ndarray")
        import scipy.sparse as sp
        adj = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(q), len(q)))
        ncomp, lab = connected_components(adj, directed=False)
        big = lab == np.argmax(np.bincount(lab))
        comp = q[big]
        if len(comp) >= min_inliers:
            n, d = fit_plane(comp)
            planes.append((n, d, comp))
        rest = rest[~best]
    return planes


# Medida da placa usada em 14/10 (caderno): ~0,40 × 0,23 m nos dois sensores. Planos maiores eram o
# tronco de quem segura ou a mesa; menores, pedaços.
BOARD_LONG_M = (0.25, 0.55)
BOARD_SHORT_M = (0.12, 0.40)


def board_candidates(p: np.ndarray, up: np.ndarray, thr: float, min_inliers: int) -> list:
    """Planos do tamanho da placa, não horizontais: lista de (n, d, pontos, extensão)."""
    out = []
    for n, d, comp in ransac_planes(p, thr, min_inliers, max_planes=6):
        if abs(n @ up) > 0.8:
            continue
        c = comp.mean(0)
        u = np.linalg.svd(comp - c, full_matrices=False)[2][:2]
        ext = np.sort(np.ptp((comp - c) @ u.T, axis=0))[::-1]
        if BOARD_LONG_M[0] <= ext[0] <= BOARD_LONG_M[1] and BOARD_SHORT_M[0] <= ext[1] <= BOARD_SHORT_M[1]:
            out.append((n, d, comp, ext))
    return out


def match_planes(cands_c: list, cands_l: list, R: np.ndarray, t: np.ndarray | None, max_deg: float, max_dd: float):
    """Par (câmera, LiDAR) cujas normais concordam por R e, se ``t`` é dado, cujas distâncias também."""
    best = None
    for c in cands_c:
        for l in cands_l:
            ang = np.degrees(np.arccos(np.clip(c[0] @ (R @ l[0]), -1, 1)))
            dd = abs(c[1] - l[1] - (c[0] @ t)) if t is not None else abs(c[1] - l[1])
            if ang <= max_deg and dd <= max_dd and (best is None or ang + 100 * dd < best[0]):
                best = (ang + 100 * dd, c, l)
    return None if best is None else best[1:]


# Montagem aproximada (só para casar planos na 1ª rodada): câmera olhando para a frente do LiDAR (+Y),
# x da câmera ≈ X do LiDAR, y da câmera (para baixo) ≈ −Z.
R_PRIOR = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def kabsch_normals(nl: np.ndarray, nc: np.ndarray) -> np.ndarray:
    H = nl.T @ nc
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def solve_rt(planes_l, planes_c, pts_l, pts_c):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    nl = np.array([p[0] for p in planes_l]); dl = np.array([p[1] for p in planes_l])
    nc = np.array([p[0] for p in planes_c]); dc = np.array([p[1] for p in planes_c])
    R = kabsch_normals(nl, nc)
    t, *_ = np.linalg.lstsq(nc, dc - dl, rcond=None)
    rng = np.random.default_rng(1)
    sl = [q[rng.choice(len(q), min(300, len(q)), replace=False)] for q in pts_l]
    sc = [q[rng.choice(len(q), min(300, len(q)), replace=False)] for q in pts_c]

    def resid(x):
        Rm = Rotation.from_rotvec(x[:3]).as_matrix()
        tt = x[3:]
        r = [(q @ Rm.T + tt) @ nc[i] - dc[i] for i, q in enumerate(sl)]           # LiDAR → plano da câmera
        r += [((q - tt) @ Rm) @ nl[i] - dl[i] for i, q in enumerate(sc)]          # câmera → plano do LiDAR
        return np.concatenate(r)

    x0 = np.r_[Rotation.from_matrix(R).as_rotvec(), t]
    sol = least_squares(resid, x0, loss="soft_l1", f_scale=0.02)
    return Rotation.from_rotvec(sol.x[:3]).as_matrix(), sol.x[3:], (R, t)


def solve(session: Path, az_center: float = 0.0, az_half: float = 40.0) -> int:
    from PIL import Image
    from scipy.spatial.transform import Rotation
    calib = session / "calib"
    P = np.load(calib / "poses.npz")
    exp = sorted(calib.glob("*zed*/export.json"))[-1].parent
    meta = json.loads((exp / "export.json").read_text(encoding="utf-8"))
    intr = meta["rectified_left_intrinsics"]
    fx, fy, cx, cy = (float(intr[k]) for k in ("fx", "fy", "cx", "cy"))
    rows = {int(r["svo_position"]): r for r in csv.DictReader((exp / "frames.csv").open(encoding="utf-8"))}
    frames = P["zed_frames"]
    depths = []
    for fr in frames:
        stack = [np.load(exp / rows[int(f)]["depth"]) for f in fr if int(f) in rows and rows[int(f)]["depth"]]
        z = np.nanmedian(np.where(np.isfinite(np.stack(stack)), np.stack(stack), np.nan), axis=0)
        depths.append(z)
    depths = np.stack(depths)
    bg_c = np.nanpercentile(depths, 90, axis=0)
    H, W = depths.shape[1:]
    vv, uu = np.mgrid[0:H, 0:W]

    # fundo do LiDAR por (anel, azimute 0,25°)
    def rimg(k):
        xyz, ring, az = P[f"lidar_xyz_{k}"], P[f"lidar_ring_{k}"], P[f"lidar_az_{k}"]
        rr = np.linalg.norm(xyz, axis=1)
        key = ring.astype(np.int64) * 1440 + (np.mod(az, 360) * 4).astype(np.int64) % 1440
        img = np.full(128 * 1440, np.inf, np.float32)
        np.minimum.at(img, key, rr)
        return xyz, rr, key, img
    L = [rimg(k) for k in range(len(frames))]
    stack_bg = np.stack([np.where(np.isfinite(l[3]), l[3], np.nan) for l in L])
    bg_l = np.nanpercentile(stack_bg, 90, axis=0)

    import pickle
    cache = calib / "candidates.pkl"
    cands = []
    if cache.exists() and cache.stat().st_mtime > (calib / "poses.npz").stat().st_mtime:
        cands = pickle.loads(cache.read_bytes())
    for k in range(len(cands), len(frames)):
        z = depths[k]
        fg = np.isfinite(z) & (z > 0.4) & (z < 4.0) & ((z < bg_c - 0.10) | ~np.isfinite(bg_c))
        u, v, zz = uu[fg], vv[fg], z[fg]
        pc = np.stack([(u - cx) * zz / fx, (v - cy) * zz / fy, zz], axis=1)
        if len(pc) > 20000:                       # amostra: a busca de vizinhos (raio 4 cm) cresce com a densidade
            pc = pc[np.random.default_rng(k).choice(len(pc), 20000, replace=False)]
        xyz, rr, key, _ = L[k]
        az_k = np.mod(P[f"lidar_az_{k}"], 360.0)
        az_k = np.where(az_k > 180, az_k - 360, az_k)
        # Só o setor que a câmera vê: em 14/10 uma pessoa parada a −65° (fora da imagem) tinha planos do
        # tamanho da placa e roubava a escolha.
        fgl = (rr < bg_l[key] - 0.10) & (rr < 4.0) & np.isfinite(bg_l[key]) & (np.abs(az_k - az_center) <= az_half)
        pl = xyz[fgl].astype(np.float64)
        if len(pl) > 15000:                       # o OT128 a ~1,5 m põe dezenas de milhares de pontos na placa
            pl = pl[np.random.default_rng(100 + k).choice(len(pl), 15000, replace=False)]
        cc = board_candidates(pc, np.array([0.0, -1.0, 0.0]), 0.02, 800) if len(pc) > 800 else []
        cl = board_candidates(pl, np.array([0.0, 0.0, 1.0]), 0.025, 120) if len(pl) > 120 else []
        cands.append((cc, cl))
        print(f"pose {k}: candidatos câmera {len(cc)}, LiDAR {len(cl)}")
    cache.write_bytes(pickle.dumps(cands))

    def pick(R, t, max_deg, max_dd):
        sel = []
        for k, (cc, cl) in enumerate(cands):
            m = match_planes(cc, cl, R, t, max_deg, max_dd)
            if m is not None:
                sel.append((k, m[0], m[1]))
        return sel

    sel = pick(R_PRIOR, None, 30.0, 0.6)                       # 1ª rodada: montagem aproximada
    if len(sel) < 3:
        print(f"só {len(sel)} poses casadas na 1ª rodada", file=sys.stderr)
        return 2
    R1, t1, _ = solve_rt([(c[2][0], c[2][1]) for c in sel], [(c[1][0], c[1][1]) for c in sel], [c[2][2] for c in sel], [c[1][2] for c in sel])
    sel = pick(R1, t1, 8.0, 0.05)                              # 2ª rodada: com a solução
    report = []
    for k, (cc, cl) in enumerate(cands):
        hit = next((x for x in sel if x[0] == k), None)
        rep = {"pose": k, "zed_frames": frames[k].tolist(), "camera_candidates": len(cc), "lidar_candidates": len(cl), "used": hit is not None}
        if hit:
            rep["camera"] = {"normal": hit[1][0].round(4).tolist(), "d_m": round(hit[1][1], 4), "points": len(hit[1][2]), "extent_m": hit[1][3].round(3).tolist()}
            rep["lidar"] = {"normal": hit[2][0].round(4).tolist(), "d_m": round(hit[2][1], 4), "points": len(hit[2][2]), "extent_m": hit[2][3].round(3).tolist()}
        report.append(rep)
    used = [x[0] for x in sel]
    planes_c = [(x[1][0], x[1][1]) for x in sel]; pts_c = [x[1][2] for x in sel]
    planes_l = [(x[2][0], x[2][1]) for x in sel]; pts_l = [x[2][2] for x in sel]
    print(f"poses consistentes na 2ª rodada: {used}")
    if len(used) < 3:
        (calib / "extrinsics_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("menos de 3 poses consistentes", file=sys.stderr)
        return 2
    nl = np.array([p[0] for p in planes_l])
    cond = float(np.linalg.svd(nl, compute_uv=False)[-1])
    R, t, (R0, t0) = solve_rt(planes_l, planes_c, pts_l, pts_c)

    def residuals(Rm, tt):
        out = []
        for i in range(len(used)):
            a = (pts_l[i] @ Rm.T + tt) @ planes_c[i][0] - planes_c[i][1]
            b = ((pts_c[i] - tt) @ Rm) @ planes_l[i][0] - planes_l[i][1]
            ang = np.degrees(np.arccos(np.clip(planes_c[i][0] @ (Rm @ planes_l[i][0]), -1, 1)))
            out.append({"pose": used[i], "lidar_to_camera_plane_rms_mm": round(float(np.sqrt(np.mean(a ** 2))) * 1e3, 1),
                        "camera_to_lidar_plane_rms_mm": round(float(np.sqrt(np.mean(b ** 2))) * 1e3, 1), "normal_angle_deg": round(float(ang), 2)})
        return out
    loo = []
    if len(used) >= 4:
        for i in range(len(used)):
            keep = [j for j in range(len(used)) if j != i]
            Ri, ti, _ = solve_rt([planes_l[j] for j in keep], [planes_c[j] for j in keep], [pts_l[j] for j in keep], [pts_c[j] for j in keep])
            loo.append((np.degrees(Rotation.from_matrix(Ri @ R.T).magnitude()), np.linalg.norm(ti - t) * 1e3))
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    eul = Rotation.from_matrix(R).as_euler("xyz", degrees=True)
    cam_in_lidar = -R.T @ t
    axis_l = R.T @ np.array([0, 0, 1.0])
    out = {
        "T_camera_lidar": T.round(6).tolist(),
        "convention": "x_camera = R·x_lidar + t; câmera = frame óptico esquerdo retificado da ZED (x direita, y baixo, z frente); "
                      "LiDAR = frame do OT128 (X vermelho, Y verde = frente, Z para cima)",
        "session": session.name, "method": "planos da placa (Kabsch nas normais + MQ na distância) refinados ponto-plano",
        "poses_used": used, "poses_total": len(frames), "normals_min_singular_value": round(cond, 3),
        "initial_T": {"R": R0.round(5).tolist(), "t_m": np.round(t0, 4).tolist()},
        "camera_position_in_lidar_m": cam_in_lidar.round(4).tolist(),
        "camera_axis_in_lidar": axis_l.round(4).tolist(),
        "camera_axis_azimuth_deg": round(float(np.degrees(np.arctan2(-axis_l[0], axis_l[1]))), 2),
        "residuals": residuals(R, t),
        "leave_one_out": None if not loo else {"rotation_deg_max": round(max(a for a, _ in loo), 3), "translation_mm_max": round(max(b for _, b in loo), 1)},
        "zed_intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": W, "height": H},
        "validated": False,
        "note": "validar visualmente as projeções (calib/overlay_*.png) antes de usar como extrinsics_file",
        "poses": report,
    }
    (calib / "extrinsics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("T_camera_lidar", "camera_position_in_lidar_m", "camera_axis_azimuth_deg", "poses_used",
                                          "normals_min_singular_value", "leave_one_out", "residuals")}, indent=1, ensure_ascii=False))

    # conferência visual: LiDAR projetado na imagem
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for k in used[:3] + used[-1:]:
        rgb = np.asarray(Image.open(exp / rows[int(frames[k][1])]["rgb"]))
        xyz = L[k][0].astype(np.float64)
        pcam = xyz @ R.T + t
        ok = pcam[:, 2] > 0.3
        u = fx * pcam[ok, 0] / pcam[ok, 2] + cx
        v = fy * pcam[ok, 1] / pcam[ok, 2] + cy
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        fig = plt.figure(figsize=(12.8, 7.2), dpi=75)
        plt.imshow(rgb)
        plt.scatter(u[inb], v[inb], c=pcam[ok][inb, 2], s=0.6, cmap="turbo", vmin=0.5, vmax=4.0)
        plt.axis("off"); plt.title(f"pose {k}: OT128 projetado na ZED (cor = profundidade 0,5–4 m)")
        fig.savefig(calib / f"overlay_pose{k}.png", bbox_inches="tight")
        plt.close(fig)
    print(f"-> {calib / 'extrinsics.json'} e overlay_pose*.png")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("session", type=Path)
    p1.add_argument("--factor", type=float, default=2.5, help="parado = movimento < factor × piso de ruído")
    p1.add_argument("--min-s", type=float, default=1.2, help="duração mínima de um trecho parado (s)")
    p2 = sub.add_parser("solve")
    p2.add_argument("session", type=Path)
    p2.add_argument("--az-center", type=float, default=0.0, help="azimute do LiDAR para onde a câmera olha (°)")
    p2.add_argument("--az-half", type=float, default=40.0, help="meia largura do setor da placa no LiDAR (°)")
    a = ap.parse_args()
    return prepare(a.session, a.factor, a.min_s) if a.cmd == "prepare" else solve(a.session, a.az_center, a.az_half)


if __name__ == "__main__":
    raise SystemExit(main())
