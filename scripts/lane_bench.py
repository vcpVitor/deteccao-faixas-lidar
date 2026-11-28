#!/usr/bin/env python3
"""Ensaio de faixas na bancada: o OT128 parado sobre a mesa observa o piso à frente (direção da ZED, +Y).

Entrada: um PCAP ou a pasta de uma sessão de windows/capture_session.py. Com --empty (gravação do piso sem
amostras), as amostras são achadas pela diferença célula a célula, sem medir onde foram colocadas.

Saída em results/lanes/bancada_<rótulo>/:
  piso.png    onde o piso aparece (pontos por volta) e sua refletividade média
  bev.png     candidatos, linhas e corredor detectados (mesmo detector clássico do Pandar128, escala de bancada)
  resumo.json altura e inclinação do sensor, tabela por distância, amostras e linhas encontradas

Uso:
  .venv/bin/python scripts/lane_bench.py /mnt/c/ot128/sessions/<sessão_amostras> --empty /mnt/c/ot128/sessions/<sessão_vazia>
  .venv/bin/python scripts/lane_bench.py data/raw/x.pcap --frames 30 --label teste
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.calibration import AngleCorrection, Firetimes, default_paths  # noqa: E402
from ot128.decoder import DecodeConfig  # noqa: E402
from ot128.lanes.bench import (  # noqa: E402
    BENCH_CANDIDATES, BENCH_CORRIDOR, BENCH_FIT, BENCH_GRID, bench_lines, distance_table, find_samples, fit_floor,
    floor_bev,
)
from ot128.lanes.bev import RoadFrame  # noqa: E402
from ot128.stream import iter_frames_pcap  # noqa: E402

UNIT_CAL = WS / "config/calibration/OT128_OT3CCE53913CCE55_angle_correction.csv"



def pcap_path(p: str) -> Path:
    path = Path(p)
    return path / "ot128" / "ot128.pcap" if path.is_dir() else path


def load_revolutions(path: Path, n: int) -> tuple[np.ndarray, np.ndarray, int]:
    cfg = DecodeConfig(angles=AngleCorrection.from_csv(UNIT_CAL),
                       firetimes=Firetimes.load(default_paths(WS)["firetimes_sdk"]),
                       min_range=0.3, max_range=30.0, dual_return_threshold=0.1)
    xyz, refl, k = [], [], 0
    for fr in iter_frames_pcap(str(path), cfg, max_frames=n):
        if not fr.complete:
            continue
        xyz.append(fr.points.xyz())
        refl.append(fr.points.intensity)
        k += 1
    if not k:
        raise SystemExit(f"{path}: nenhuma volta completa")
    return np.concatenate(xyz).astype(np.float64), np.concatenate(refl), k


def show(ax, img, title, cmap, vmin, vmax, label):
    """Imagem do BEV vista de trás do sensor: frente para cima, esquerda à esquerda."""
    g = BENCH_GRID
    im = ax.imshow(img.T[::-1, :], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
                   extent=(g.y_max, g.y_min, g.x_min, g.x_max))
    ax.set_xlabel("y (m, esquerda +)")
    ax.set_ylabel("x à frente (m)")
    ax.set_title(title, fontsize=10)
    ax.figure.colorbar(im, ax=ax, label=label, shrink=0.8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", help="PCAP ou pasta de sessão com as amostras / minipista")
    ap.add_argument("--empty", help="PCAP ou pasta de sessão com o piso vazio (mesma posição do sensor)")
    ap.add_argument("--frames", type=int, default=50, help="voltas acumuladas (sensor parado)")
    ap.add_argument("--forward-az", type=float, default=0.0, help="azimute do sensor que aponta para a frente")
    ap.add_argument("--floor-z-max", type=float, default=-0.5, help="só pontos abaixo disto ajustam o piso (m)")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cap = pcap_path(a.capture)
    label = a.label or (cap.parent.parent.name if cap.name == "ot128.pcap" else cap.stem)
    out = WS / "results/lanes" / f"bancada_{label}"
    out.mkdir(parents=True, exist_ok=True)

    xyz, refl, revs = load_revolutions(cap, a.frames)
    ref_xyz = xyz
    if a.empty:
        e_xyz, e_refl, e_revs = load_revolutions(pcap_path(a.empty), a.frames)
        ref_xyz = e_xyz                     # piso ajustado na gravação vazia, usado nas duas: células alinhadas
    n, d, _ = fit_floor(ref_xyz, z_max=a.floor_z_max)
    tilt = float(np.degrees(np.arccos(min(1.0, n[2]))))
    frame = RoadFrame.from_ground(n, d, a.forward_az)
    fb = floor_bev(xyz, refl, frame, revs)
    summary = {"date": str(date.today()), "capture": str(cap), "empty": str(pcap_path(a.empty)) if a.empty else None,
               "revolutions": revs, "sensor_height_m": round(d, 3), "floor_tilt_deg": round(tilt, 2),
               "floor_normal_sensor": n.round(4).tolist(), "forward_azimuth_deg": a.forward_az,
               "grid": asdict(BENCH_GRID), "by_distance": distance_table(fb)}
    print(f"{cap}: {revs} voltas | sensor a {d:.3f} m do piso, inclinação {tilt:.2f}°")
    if a.empty:
        n2, d2, _ = fit_floor(xyz, z_max=a.floor_z_max)
        summary["floor_check_capture_vs_empty"] = {"dheight_m": round(d2 - d, 4),
                                                   "dangle_deg": round(float(np.degrees(np.arccos(min(1.0, n @ n2)))), 3)}
        eb = floor_bev(e_xyz, e_refl, frame, e_revs)
        blobs = find_samples(fb, eb)
        summary["samples"] = [asdict(b) for b in blobs]
        print(f"  piso da gravação com amostras × vazia: Δaltura {d2 - d:+.4f} m")
        for b in blobs:
            print(f"  amostra em x {b.x_m[0]:.2f}–{b.x_m[1]:.2f} m, y {b.y_m[0]:+.2f}–{b.y_m[1]:+.2f} m: "
                  f"refl. {b.refl_sample_p50:.0f} × piso {b.refl_floor_p50:.0f} ({b.ratio:.1f}×), "
                  f"{b.points_per_rev:.1f} pontos/volta, {b.area_m2 * 1e4:.0f} cm²")
        if not blobs:
            print("  nenhuma região mais refletiva que o piso vazio")
    for row in summary["by_distance"]:
        print(f"  x {row['x_m'][0]:.1f}–{row['x_m'][1]:.1f} m: piso visível {row['visible_m2']:.2f} m², "
              f"{row['points_per_rev_per_m2']:.0f} pontos/volta/m², refl. p10/p50/p90 {row['refl_p10_p50_p90']}")

    cand, lines, cor = bench_lines(fb)
    summary["detector"] = {"candidates": asdict(BENCH_CANDIDATES), "fit": asdict(BENCH_FIT),
                           "corridor": asdict(BENCH_CORRIDOR), "candidate_cells": int(cand.sum()),
                           "lines": [{"x_m": [round(ln.x_min, 3), round(ln.x_max, 3)],
                                      "y_mid_m": round(float(ln.y_at(0.5 * (ln.x_min + ln.x_max))), 3),
                                      "rms_m": round(ln.rms, 4), "cells": ln.n_cells} for ln in lines],
                           "corridor_status": cor.status,
                           "corridor_width_m": None if cor.width is None else round(cor.width, 3)}
    print(f"  detector: {int(cand.sum())} células candidatas, {len(lines)} linhas, corredor: {cor.status}"
          + (f", largura {cor.width:.3f} m" if cor.width is not None else ""))

    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    show(ax[0], np.where(fb.count > 0, fb.count / revs, np.nan), "piso visto (pontos por volta por célula de 2 cm)",
         "viridis", 0, None, "pontos/volta")
    show(ax[1], np.where(fb.count > 0, fb.mean, np.nan), "refletividade média do piso (byte)", "magma", 0, 60, "byte")
    fig.suptitle(f"{label}: sensor a {d:.2f} m do piso, {revs} voltas", fontsize=11)
    fig.savefig(out / "piso.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    show(ax, np.where(fb.count > 0, fb.mean, np.nan), f"detector: {len(lines)} linhas, corredor {cor.status}",
         "gray", 0, 60, "byte")
    r, c = np.nonzero(cand)
    cx, cy = BENCH_GRID.to_metric(r, c)
    ax.scatter(cy, cx, s=2, c="red", label="candidatos")
    for ln in lines:
        q = ln.polyline(0.05)
        ax.plot(q[:, 1], q[:, 0], c="cyan", lw=2)
    xs = np.linspace(BENCH_GRID.x_min, BENCH_GRID.x_max, 200)
    ax.plot(cor.center_at(xs), xs, c="magenta", lw=2, label="centro do corredor")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out / "bev.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    json.dump(summary, open(out / "resumo.json", "w"), indent=1, ensure_ascii=False)
    np.savez_compressed(out / "floor_bev.npz", count=fb.count, mean=fb.mean, vmax=fb.vmax)
    print(f"Saída: {out}/")


if __name__ == "__main__":
    main()
