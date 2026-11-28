#!/usr/bin/env python3
"""Deslocamento de tempo ZED ↔ OT128 por um evento visto pelos dois: uma placa movida perto/longe.

Entrada: uma sessão de ``windows/capture_session.py`` gravada enquanto alguém aproxima e afasta uma placa
da ZED, com paradas, e o resumo de profundidade da ZED (``windows/zed_capture/zed_depth_grid.py``).

1. OT128: para cada volta e cada faixa de 1° de azimute, a menor distância (0,5–3 m) dos canais entre
   −20° e +5° de elevação, com o instante do pacote no relógio DO SENSOR convertido para o host pelo
   ajuste da envoltória (``fit_clock_model``) — não o instante de leitura, que tem fila.
2. A placa é o que os DOIS sensores veem mexer igual: depois de uma mediana móvel no tempo, escolhe as
   faixas de azimute e as células da grade da ZED cuja correlação com o outro sensor (atrasos de ±400 ms,
   passo de 50 ms) fica a 5 % da melhor. Escolher pela maior variação falhou (14/10): retornos espúrios
   perto do alcance mínimo e bordas placa/fundo variam mais que a placa.
3. ``Δ`` por correlação (passo de 1 ms; também por quartos) e por transição: instante em que cada sensor
   cruza o meio entre os patamares antes/depois. Aproximar e afastar dão vieses opostos (a placa ocupa mais
   ou menos faixas/células); a média das duas direções cancela isso em primeira ordem.

``Δ`` > 0: para o mesmo instante físico, o timestamp ``IMAGE`` da ZED é MAIOR que o do OT128 convertido.

Uso (Windows, venv da ZED, para ler o PCAP no disco local):
  python scripts/sync_board_test.py C:\\ot128\\sessions\\<sessão>  [--plot saída.png (exige matplotlib)]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ot128.calibration import AngleCorrection  # noqa: E402
from ot128.decoder import parse_fields, stack_payloads  # noqa: E402
from ot128.pcap import iter_udp  # noqa: E402
from ot128.sync import fit_clock_model  # noqa: E402

WS = Path(__file__).resolve().parents[1]
UNIT_CAL = WS / "config/calibration/OT128_OT3CCE53913CCE55_angle_correction.csv"


def lidar_sector_minima(pcap: Path, calib: AngleCorrection, elev=(-20.0, 5.0), rng=(0.5, 3.0), bin_deg=1.0,
                        chunk=100_000):
    """(M[volta, faixa] menor distância, T[volta, faixa] tempo do sensor em ns, sensor_ns e host_ns por pacote)."""
    band = np.flatnonzero((calib.elevation_deg >= elev[0]) & (calib.elevation_deg <= elev[1]))
    nb = int(round(360 / bin_deg))
    mins, tsum, tcnt = {}, {}, {}
    sens_all, host_all = [], []
    state = {"rev": 0, "last_az": None}
    buf, stamps = [], []

    def flush():
        raw, lay, keep = stack_payloads(buf)
        f = parse_fields(raw, lay)
        host = np.asarray(stamps, np.int64)[keep]
        sens_all.append(f.sensor_time_ns); host_all.append(host)
        az0 = f.azimuth_raw[:, 0].astype(np.int64)
        wrap = np.r_[False, np.diff(az0) < -18000]
        if state["last_az"] is not None and az0[0] < state["last_az"] - 18000:
            wrap[0] = True
        rev = state["rev"] + np.cumsum(wrap)
        state["rev"], state["last_az"] = int(rev[-1]), int(az0[-1])
        d = f.distance_raw[:, :, band].astype(np.float32) * 0.004
        d[(d < rng[0]) | (d > rng[1])] = np.inf
        dmin = d.min(axis=1)                                         # (N, canais da faixa): menor dos dois retornos
        az = (az0[:, None] / 100.0 + calib.azimuth_deg[band][None, :]) % 360.0
        b = np.minimum((az / bin_deg).astype(np.int64), nb - 1)
        key = rev[:, None] * nb + b                                   # (N, C)
        t = np.broadcast_to(f.sensor_time_ns[:, None], key.shape)
        k, v, tt = key.ravel(), dmin.ravel(), t.ravel()
        ok = np.isfinite(v)
        k, v, tt = k[ok], v[ok], tt[ok]
        order = np.lexsort((v, k))                                    # por chave, menor distância primeiro
        k, v, tt = k[order], v[order], tt[order]
        first = np.r_[True, k[1:] != k[:-1]]
        for kk, vv, t0 in zip(k[first], v[first], tt[first]):
            if kk not in mins or vv < mins[kk]:
                mins[kk], tsum[kk] = vv, t0

    for r in iter_udp(pcap, dst_port=2368):
        buf.append(r.payload); stamps.append(r.ts_ns)
        if len(buf) >= chunk:
            flush(); buf, stamps = [], []
    if buf:
        flush()
    nrev = state["rev"] + 1
    M = np.full((nrev, nb), np.nan, np.float32)
    T = np.zeros((nrev, nb), np.int64)
    for kk, vv in mins.items():
        M[kk // nb, kk % nb] = vv
        T[kk // nb, kk % nb] = tsum[kk]
    return M, T, np.concatenate(sens_all), np.concatenate(host_all)


def recut(M: np.ndarray, T: np.ndarray, cut_deg: int = 180) -> tuple[np.ndarray, np.ndarray]:
    """Reagrupa as voltas para começarem em ``cut_deg`` (o azimute cresce com o tempo dentro da volta).

    As voltas vêm cortadas em 0°: com a placa perto de 0°, as faixas 0–8° e 330–359° da mesma "volta"
    seriam duas passagens do feixe com ~90 ms de diferença (14/10: misturava passagens e desordenava o
    tempo). Cortar do lado oposto à câmera mantém o setor da placa numa única passagem.
    """
    M2, T2 = M.copy(), T.copy()
    M2[:-1, :cut_deg], T2[:-1, :cut_deg] = M[1:, :cut_deg], T[1:, :cut_deg]
    M2[-1, :cut_deg], T2[-1, :cut_deg] = np.nan, 0
    return M2, T2


def rolling_median(series: np.ndarray, k: int = 5) -> np.ndarray:
    """Mediana móvel no tempo (eixo 0), ignorando NaN: remove pontos isolados e preserva degraus."""
    pad = k // 2
    x = np.pad(series, [(pad, pad)] + [(0, 0)] * (series.ndim - 1), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(x, k, axis=0)
    with np.errstate(all="ignore"):
        return np.nanmedian(win, axis=-1)


def cross_select(M: np.ndarray, t_rev: np.ndarray, Z: np.ndarray, tz: np.ndarray, frac: float = 0.95):
    """Máscaras (faixas do LiDAR, células da ZED) que mais se correlacionam com o outro sensor."""
    Mf, Zf = rolling_median(M, 5), rolling_median(Z, 5)
    grid = np.arange(max(t_rev[0], tz[0]) + 5e8, min(t_rev[-1], tz[-1]) - 5e8, 5e7)

    def resample(t, X):
        out = np.full((len(grid), X.shape[1]), np.nan)
        for j in range(X.shape[1]):
            m = np.isfinite(X[:, j])
            if m.mean() > 0.6:
                out[:, j] = np.interp(grid, t[m], X[m, j])
        return out

    def norm(X):
        X = X - np.nanmean(X, 0)
        sd = np.nanstd(X, 0)
        sd[~np.isfinite(sd) | (sd < 0.03)] = np.nan          # regiões paradas não entram
        return np.nan_to_num(X / sd)

    Ln, Cn = norm(resample(t_rev, Mf)), norm(resample(tz.astype(np.float64), Zf))
    n, best = len(grid), np.zeros((Ln.shape[1], Cn.shape[1]))
    for sh in range(-8, 9):
        R = (Ln[: n - sh].T @ Cn[sh:] / (n - sh)) if sh >= 0 else (Ln[-sh:].T @ Cn[: n + sh] / (n + sh))
        best = np.maximum(best, np.abs(R))
    bl, bc = best.max(1), best.max(0)
    return bl >= frac * bl.max(), bc >= frac * bc.max(), float(bl.max())


def transitions(tl, dl, tz, dz, step_m=(0.1, 0.15)):
    """Δ (ms) de cada transição pelo cruzamento do meio entre patamares; separa afastar (+) e aproximar (−)."""
    dlf, dzf = rolling_median(dl[:, None], 3)[:, 0], rolling_median(dz[:, None], 3)[:, 0]
    zs = np.convolve(dzf, np.ones(5) / 5, mode="same")
    cand = np.flatnonzero(np.abs(np.gradient(zs, tz / 1e9)) > 0.3)

    def plateau(t, x, a, b):
        m = (t >= a) & (t < b)
        return np.nanmedian(x[m]) if m.any() else np.nan

    def cross(t, x, lo, hi, a, b):
        mid = 0.5 * (a + b)
        m = (t >= lo) & (t <= hi)
        tt, xx = t[m].astype(np.float64), x[m]
        i = np.flatnonzero(np.sign(xx[:-1] - mid) * np.sign(xx[1:] - mid) < 0)
        if not len(i):
            return np.nan
        i = i[0]
        return tt[i] + (mid - xx[i]) * (tt[i + 1] - tt[i]) / (xx[i + 1] - xx[i])

    out = []
    for g in np.split(cand, np.flatnonzero(np.diff(cand) > 10) + 1):
        if len(g) < 2:
            continue
        tc = tz[g[len(g) // 2]]
        z0, z1 = plateau(tz, dzf, tc - 1.6e9, tc - 0.6e9), plateau(tz, dzf, tc + 0.6e9, tc + 1.6e9)
        l0, l1 = plateau(tl, dlf, tc - 1.6e9, tc - 0.6e9), plateau(tl, dlf, tc + 0.6e9, tc + 1.6e9)
        if abs(z1 - z0) > step_m[1] and abs(l1 - l0) > step_m[0] and np.sign(z1 - z0) == np.sign(l1 - l0):
            d = (cross(tz, dzf, tc - 8e8, tc + 8e8, z0, z1) - cross(tl, dlf, tc - 8e8, tc + 8e8, l0, l1)) / 1e6
            if np.isfinite(d):
                out.append((round(float(d), 1), "afastar" if z1 > z0 else "aproximar"))
    return out


def best_lag(tl: np.ndarray, dl: np.ndarray, tz: np.ndarray, dz: np.ndarray, lags_ms=np.arange(-400, 401, 1)):
    """Δ (ms) que maximiza a correlação entre d_lidar(t) e d_zed(t + Δ) interpolado."""
    corr = np.full(len(lags_ms), np.nan)
    for i, lag in enumerate(lags_ms):
        q = tl + int(lag * 1e6)
        ok = (q >= tz[0]) & (q <= tz[-1]) & np.isfinite(dl)
        if ok.sum() < 20:
            continue
        zi = np.interp(q[ok], tz, dz)
        corr[i] = np.corrcoef(dl[ok], zi)[0, 1]
    i = int(np.nanargmax(corr))
    lag = float(lags_ms[i])
    if 0 < i < len(lags_ms) - 1 and np.all(np.isfinite(corr[i - 1:i + 2])):   # refino parabólico
        c0, c1, c2 = corr[i - 1:i + 2]
        den = c0 - 2 * c1 + c2
        if den < 0:
            lag += 0.5 * (c0 - c2) / den * float(lags_ms[1] - lags_ms[0])
    return lag, float(np.nanmax(corr)), corr


def poly_lag(tl, yl, tz, yz, deg: int = 3, lags_ms=np.arange(-400, 401, 1)):
    """Δ (ms) que minimiza o RMS de ``yl ≈ polinômio(yz(t + Δ))``. O polinômio absorve a geometria diferente
    dos dois sensores (a 40 cm um do outro): com relação só linear, aproximar/afastar davam vieses opostos."""
    rms = np.full(len(lags_ms), np.nan)
    for i, lag in enumerate(lags_ms):
        q = tl + int(lag * 1e6)
        ok = (q >= tz[0]) & (q <= tz[-1]) & np.isfinite(yl)
        if ok.sum() < 20:
            continue
        z = np.interp(q[ok], tz, yz)
        z = (z - z.mean()) / (z.std() + 1e-12)
        A = np.vander(z, deg + 1)
        coef, *_ = np.linalg.lstsq(A, yl[ok], rcond=None)
        rms[i] = np.sqrt(np.mean((yl[ok] - A @ coef) ** 2))
    i = int(np.nanargmin(rms))
    lag = float(lags_ms[i])
    if 0 < i < len(lags_ms) - 1 and np.all(np.isfinite(rms[i - 1:i + 2])):
        r0, r1, r2 = rms[i - 1:i + 2]
        den = r0 - 2 * r1 + r2
        if den > 0:
            lag -= 0.5 * (r2 - r0) / den * float(lags_ms[1] - lags_ms[0])
    return lag, float(rms[i]), rms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()

    calib = AngleCorrection.from_csv(UNIT_CAL)
    M, T, sens, host = lidar_sector_minima(a.session / "ot128" / "ot128.pcap", calib)
    model = fit_clock_model(sens, host, reference="host Windows (GetSystemTimePreciseAsFileTime)")
    M, T = recut(M, T, 180)
    grid = np.load(next((a.session / "zed").glob("*/capture_grid.npz")))
    tz_all = grid["image_ns"]
    Z = grid["z_median"].reshape(len(tz_all), -1)
    shape = grid["z_median"].shape[1:]
    rev_sensor = np.nanmean(np.where(T > 0, T, np.nan), axis=1)
    okr = np.isfinite(rev_sensor)
    t_rev = rev_sensor[okr] + model.offset_ns + (rev_sensor[okr] - model.epoch_ns) * model.drift_ppm * 1e-6
    sel_l, sel_z, r_select = cross_select(M[okr], t_rev, Z, tz_all)
    with np.errstate(all="ignore"):
        Ms = np.where(sel_l[None, :], M, np.nan)
        dl = np.nanmedian(Ms, axis=1)
        tl_s = np.array([np.mean(T[r][np.isfinite(Ms[r])]) if np.isfinite(dl[r]) else np.nan for r in range(M.shape[0])])
        dz = np.nanmedian(Z[:, sel_z], axis=1)
    keep = np.isfinite(dl) & np.isfinite(tl_s)
    tl_sensor = tl_s[keep].astype(np.int64)
    tl = tl_sensor + model.offset_ns + np.rint((tl_sensor - model.epoch_ns) * model.drift_ppm * 1e-6).astype(np.int64)
    dl = dl[keep]
    okz = np.isfinite(dz)
    tz, dz = tz_all[okz], dz[okz]
    zr = np.interp(np.arange(tz[0], tz[-1], 50_000_000), tz, dz)
    spec = np.abs(np.fft.rfft(zr - zr.mean()))
    freqs = np.fft.rfftfreq(len(zr), 0.05)
    f_dom = float(freqs[1 + np.argmax(spec[1:])]) if len(spec) > 1 else 0.0

    lag_lin, corr, curve = best_lag(tl, dl, tz, dz)
    lag, rms, _ = poly_lag(tl, dl, tz, dz)
    seg = []
    edges = np.linspace(tl[0], tl[-1], 5)
    for s0, s1 in zip(edges[:-1], edges[1:]):
        m = (tl >= s0) & (tl <= s1)
        if m.sum() >= 40 and np.nanstd(dl[m]) > 0.05:      # trechos parados não informam o atraso
            seg.append(round(poly_lag(tl[m], dl[m], tz, dz)[0], 1))
    az_sel = np.flatnonzero(sel_l)
    trans = transitions(tl, dl, tz, dz)
    up = [d for d, k in trans if k == "afastar"]
    dn = [d for d, k in trans if k == "aproximar"]
    sym = 0.5 * (float(np.median(up)) + float(np.median(dn))) if up and dn else None
    out = {
        "session": a.session.name,
        "lag_ms_zed_minus_lidar": round(lag, 1),
        "lag_method": "mapeamento cúbico ZED->LiDAR + atraso (poly_lag)",
        "fit_rms_m": round(rms, 4),
        "lag_ms_linear_correlation": round(lag_lin, 1),
        "correlation": round(corr, 4),
        "lag_ms_by_quarter": seg,
        "lag_ms_quarter_median": round(float(np.median(seg)), 1) if seg else None,
        "lag_spread_ms": round(float(np.std(seg)), 1) if len(seg) >= 2 else None,
        "transitions_ms": {"afastar": up, "aproximar": dn,
                           "symmetric_mean_ms": round(sym, 1) if sym is not None else None,
                           "asymmetry_ms": round(0.5 * (float(np.median(up)) - float(np.median(dn))), 1) if up and dn else None},
        "selection_correlation": round(r_select, 3),
        "lidar": {"revolutions": int(M.shape[0]), "board_azimuth_bins_deg": az_sel.tolist(),
                  "n_bins": int(sel_l.sum()), "distance_m_range": [round(float(np.nanmin(dl)), 3), round(float(np.nanmax(dl)), 3)],
                  "clock_drift_ppm": round(model.drift_ppm, 3), "clock_residual_p99_us": round(model.residual_p99_ns / 1e3, 1)},
        "motion_dominant_hz": round(f_dom, 3),
        "zed": {"frames": int(len(tz)), "cells_row_col": [list(divmod(int(i), shape[1])) for i in np.flatnonzero(sel_z)],
                "depth_m_range": [round(float(np.nanmin(dz)), 3), round(float(np.nanmax(dz)), 3)]},
        "convention": "lag > 0: para o mesmo instante físico, o IMAGE da ZED é maior que o tempo do OT128 convertido ao host",
    }
    np.savez_compressed(a.session / "sync_board_debug.npz", M=M, T=T, offset_ns=model.offset_ns, drift_ppm=model.drift_ppm,
                        epoch_ns=model.epoch_ns)
    (a.session / "sync_board.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(a.session / "sync_board_series.npz", tl=tl, dl=dl, tz=tz, dz=dz, lags_ms=np.arange(-400, 401, 1), corr=curve)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
        t0 = tl[0]
        ax[0].plot((tl - t0) / 1e9, dl, ".-", ms=2, lw=0.8, label="OT128: distância da placa (m)")
        ax[0].plot((tz - t0 - lag * 1e6) / 1e9, dz, ".-", ms=2, lw=0.8, label=f"ZED: profundidade (m), deslocada {lag:.1f} ms")
        ax[0].set_xlabel("tempo (s)"); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[1].plot(np.arange(-400, 401, 1), curve); ax[1].axvline(lag, color="k", lw=0.8)
        ax[1].set_xlabel("Δ (ms)"); ax[1].set_ylabel("correlação"); ax[1].grid(alpha=0.3)
        fig.savefig(a.plot, dpi=110)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
