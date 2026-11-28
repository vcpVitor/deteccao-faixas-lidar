#!/usr/bin/env python3
"""Verifica a orientação de montagem do OT128 a partir de uma captura (IMU + geometria da cena).

Saída: vetor de gravidade médio do IMU, inclinações (roll/pitch) implícitas, planos horizontais grandes
abaixo (z<0) e acima (z>0) do sensor, e a conclusão (em pé / invertido) por cada evidência.
Uso: .venv/bin/python scripts/orientation_check.py <captura.pcap> [--frames 5] [--json saida.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ot128.calibration import AngleCorrection, Firetimes, default_paths  # noqa: E402
from ot128.decoder import DecodeConfig, parse_fields, stack_payloads  # noqa: E402
from ot128.pcap import iter_udp  # noqa: E402
from ot128.processing import _plane_ransac  # noqa: E402
from ot128.stream import iter_frames  # noqa: E402

WS = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcap")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()

    pay = [r.payload for r in iter_udp(a.pcap, dst_port=2368)]
    raw, lay, _ = stack_payloads(pay)
    f = parse_fields(raw, lay)
    acc = f.imu["acc_g"].mean(axis=0)
    g = acc / np.linalg.norm(acc)
    roll = np.degrees(np.arctan2(acc[1], acc[2]))
    pitch = np.degrees(np.arctan2(-acc[0], np.hypot(acc[1], acc[2])))
    print(f"pacotes: {len(pay)} | IMU acc média (g): {acc.round(4)} |a|={np.linalg.norm(acc):.3f} | "
          f"roll {roll:+.1f}° pitch {pitch:+.1f}° | temp {f.imu['temperature_c'].mean():.1f} °C")

    cal = WS / "config/calibration/OT128_OT3CCE53913CCE55_angle_correction.csv"
    cfg = DecodeConfig(angles=AngleCorrection.from_csv(cal if cal.exists() else default_paths(WS)["angle_design"]),
                       firetimes=Firetimes.load(default_paths(WS)["firetimes_sdk"]), min_range=0.5, max_range=60,
                       dual_return_threshold=0.1)
    xyz = []
    for k, fr in enumerate(iter_frames(((0, p) for p in pay), cfg)):
        xyz.append(fr.points.xyz())
        if k + 1 >= a.frames:
            break
    if not xyz:
        print("nenhum quadro completo na captura")
        return 2
    X = np.vstack(xyz).astype(float)
    rng = np.random.default_rng(0)
    planes = {}
    for side, name in ((-1, "abaixo (z<0)"), (1, "acima (z>0)")):
        S = X[side * X[:, 2] > 0.15]
        if len(S) > 80_000:
            S = S[rng.choice(len(S), 80_000, replace=False)]
        best = None
        rem = np.ones(len(S), bool)
        for _ in range(3):
            idx = np.flatnonzero(rem)
            if len(idx) < 300:
                break
            r = _plane_ransac(S[idx], 0.05, 300, rng, 8.0)
            if r is None:
                break
            n, d, inl = r
            P = S[idx[inl]]
            ext = float(np.ptp(np.percentile(P[:, 0], [2, 98])) * np.ptp(np.percentile(P[:, 1], [2, 98])))
            cand = {"z_m": round(float(P[:, 2].mean()), 3), "points": int(inl.sum()), "extent_m2": round(ext, 1)}
            if best is None or ext > best["extent_m2"]:
                best = cand
            rem[idx[inl]] = False
        planes[name] = best
        print(f"maior plano horizontal {name}: {best}  | pontos com |z|>0,3 m nesse lado: {(side * X[:, 2] > 0.3).sum():,}")
    # Evidência principal: o IMU (verificado por teste de virada em 13/10/2026: +1 g em +Z com o sensor em pé).
    imu = "em pé (+Z para cima)" if acc[2] > 0.5 else ("invertido (+Z para baixo)" if acc[2] < -0.5 else "inclinado/de lado")
    # Evidência geométrica secundária: o ponto mais baixo visto longe do sensor no referencial "IMU para cima".
    up = g if abs(g[2]) > 0.5 else np.array([0.0, 0.0, 1.0])
    h = X @ up
    far = np.hypot(X[:, 0], X[:, 1]) > 1.5
    lowest = float(np.percentile(h[far], 0.5)) if far.any() else float("nan")
    print(f"IMU: {imu} | ponto mais baixo visível além de 1,5 m (ao longo da vertical do IMU): {lowest:+.2f} m "
          f"(≈ −altura do sensor se o piso estiver visível)")
    print("Obs.: o 'maior plano horizontal' acima é só informativo — em salas com prateleiras/estruturas ele engana.")
    geo = imu
    if a.json:
        json.dump({"pcap": a.pcap, "imu_acc_g": acc.tolist(), "roll_deg": roll, "pitch_deg": pitch, "planes": planes,
                   "imu_says": imu, "lowest_visible_m": lowest}, open(a.json, "w"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
