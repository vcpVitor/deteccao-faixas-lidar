#!/usr/bin/env python3
"""Analisa gravações de campo do OT128 no rack de teto: ruas do campus (--preset rua) ou pista do VPE (--preset pista).

  rua   : por volta, ajusta o chão, monta o BEV no formato do Pandar128 e roda o detector clássico e, com
          --weights, a rede; o corredor é o do carro (limites esquerdo/direito e centro).
  pista : carro parado ao lado da pista; acumula voltas, acha a faixa da pista (par de linhas a 0,6–1,4 m) e mede
          onde o VPE está dentro dela, volta a volta.

Saída em results/lanes/campo_<rótulo>/: quadros.csv (uma linha por volta processada), imu.csv (rua: giroscópio
e acelerômetro do OT128, para sincronizar com o yaw rate do carro), resumo.json, video.mp4
(vista de cima, frente para cima) e algumas figuras PNG.

Uso:
  .venv/bin/python scripts/lane_field.py /mnt/c/ot128/sessions/<sessão_rua> --preset rua --weights data/models/lanes/unet_r18_v1.pt
  .venv/bin/python scripts/lane_field.py /mnt/c/ot128/sessions/<sessão_pista> --preset pista --lane-width 1.0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import deque
from dataclasses import asdict
from datetime import date
from pathlib import Path

import cv2
import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.calibration import AngleCorrection, Firetimes, default_paths  # noqa: E402
from ot128.decoder import DecodeConfig  # noqa: E402
from ot128.lanes.bench import fit_floor  # noqa: E402
from ot128.lanes.bev import RoadFrame, points_to_bev, rasterize  # noqa: E402
from ot128.lanes.classic import CLASSICOS, candidate_mask  # noqa: E402
from ot128.lanes.field import PRESETS, object_in_lane, track_lanes  # noqa: E402
from ot128.lanes.geometry import fit_lines, mask_points, select_corridor  # noqa: E402
from ot128.lanes.offset import lateral_offset  # noqa: E402
from ot128.provenance import provenance  # noqa: E402
from ot128.stream import imu_from_pcap, iter_frames_pcap  # noqa: E402

UNIT_CAL = WS / "config/calibration/OT128_OT3CCE53913CCE55_angle_correction.csv"
STATIONS = (5.0, 10.0, 15.0, 20.0)


def pcap_path(p: str) -> Path:
    path = Path(p)
    return path / "ot128" / "ot128.pcap" if path.is_dir() else path


def draw_line(img, grid, xy, color, thick=2):
    r, c = grid.to_pixel(xy[:, 0], xy[:, 1])
    pts = np.column_stack([c, r]).round().astype(np.int32)
    cv2.polylines(img, [pts], False, color, thick, cv2.LINE_AA)


def render(grid, bev, cand, layers, texts):
    """BEV em tons de cinza + candidatas + camadas [(polilinha (N,2), cor)], girado com a frente para cima."""
    g = np.clip(bev / 0.8 * 255, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    img[cand] = (0, 0, 255)
    for xy, color in layers:
        if len(xy) >= 2:
            draw_line(img, grid, xy, color)
    img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    for i, t in enumerate(texts):
        cv2.putText(img, t, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def corridor_row(prefix, cor):
    yl, yr = cor.bounds_at(np.array(STATIONS))
    row = {f"{prefix}_status": cor.status, f"{prefix}_width": "" if cor.width is None else f"{cor.width:.3f}"}
    for s, c in zip(STATIONS, 0.5 * (yl + yr)):
        row[f"{prefix}_center_{s:g}m"] = "" if np.isnan(c) else f"{c:.3f}"
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", help="PCAP ou pasta de sessão (windows/capture_session.py)")
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--weights", default="", help="pesos da rede (preset rua)")
    ap.add_argument("--start", type=float, default=0.0, help="pula os primeiros N s")
    ap.add_argument("--seconds", type=float, default=0.0, help="processa só N s (0 = tudo)")
    ap.add_argument("--every", type=int, default=1, help="processa 1 a cada N voltas")
    ap.add_argument("--accumulate", type=int, default=0, help="voltas somadas (0 = padrão do preset)")
    ap.add_argument("--forward-az", type=float, default=0.0, help="azimute do sensor que aponta para a frente do carro")
    ap.add_argument("--lane-width", type=float, default=0.0, help="largura medida com trena (m), para o erro")
    ap.add_argument("--label", default="")
    ap.add_argument("--png-every", type=int, default=50)
    ap.add_argument("--classico", choices=sorted(CLASSICOS) + ["ambos"], default="ambos",
                    help="rua: variante do método tradicional; ambos = absoluto (colunas classico_*, principal do "
                         "estudo 1) e razão (colunas razao_*, não depende da escala de refletividade do sensor)")
    ap.add_argument("--sem-imu", action="store_true",
                    help="rua: não exporta imu.csv (giroscópio do OT128, para sincronizar pelo yaw rate do carro)")
    ap.add_argument("--offset-x", type=float, default=None,
                    help="rua: calcula o offset lateral neste x (m à frente da origem do LiDAR; ex.: posição da câmera)")
    ap.add_argument("--offset-sinal", type=float, default=1.0, help="+1: positivo com o carro à esquerda do centro")
    a = ap.parse_args()
    prov = provenance(WS, ("ot128/*.py", "ot128/lanes/*.py", "scripts/lane_field.py"))

    preset = PRESETS[a.preset]
    grid = preset.grid
    acc = a.accumulate or preset.accumulate
    cap = pcap_path(a.capture)
    label = a.label or f"{a.preset}_{cap.parent.parent.name if cap.name == 'ot128.pcap' else cap.stem}"
    out = WS / "results/lanes" / f"campo_{label}"
    out.mkdir(parents=True, exist_ok=True)
    predict = None
    if a.weights and preset.use_net:
        from ot128.lanes.net import load_predictor
        predict, _ = load_predictor(a.weights)

    cfg = DecodeConfig(angles=AngleCorrection.from_csv(UNIT_CAL),
                       firetimes=Firetimes.load(default_paths(WS)["firetimes_sdk"]),
                       min_range=0.5, max_range=60.0, dual_return_threshold=0.1)
    window = deque(maxlen=acc)
    road = None
    writer = None
    rows, t0, k_done = [], None, 0
    fields = ["t_s", "host_s", "volta", "altura_m", "status"]
    principal = "absoluto" if a.classico == "ambos" else a.classico
    dets = ("classico", "razao", "rede") if a.classico == "ambos" else ("classico", "rede")
    if preset.name == "rua":
        fields += [f"{det}_{f}" for det in dets
                   for f in ["status", "width", "offset_m"] + [f"center_{s:g}m" for s in STATIONS]]
    else:
        fields += ["faixas", "largura_m", "vpe_x_m", "vpe_desvio_m", "vpe_pontos"]
    fcsv = open(out / "quadros.csv", "w", newline="")
    w = csv.DictWriter(fcsv, fieldnames=fields)
    w.writeheader()
    for k, fr in enumerate(iter_frames_pcap(str(cap), cfg)):
        if not fr.complete or len(fr.points) == 0:
            continue
        t = fr.points.timestamp_ns.min() / 1e9
        t0 = t if t0 is None else t0
        ts = t - t0
        if ts < a.start:
            continue
        if a.seconds and ts > a.start + a.seconds:
            break
        xyz = fr.points.xyz().astype(np.float64)
        window.append((xyz, fr.points.intensity))
        if k % a.every:
            continue
        host = fr.points.meta.get("host_ns_first")
        row = {"t_s": f"{ts:.3f}", "host_s": "" if host is None else f"{host / 1e9:.6f}", "volta": k}
        try:
            if road is None or preset.name == "rua":       # rua: o carro inclina; pista: carro parado, um ajuste só
                n, d, _ = fit_floor(xyz, z_max=-0.8, r_range=(3.0, 30.0), iters=200, max_points=20_000)
                road = RoadFrame.from_ground(n, d, a.forward_az)
                row["altura_m"] = f"{d:.3f}"
        except ValueError:
            row["status"] = "sem chão"
            rows.append(row)
            w.writerow(row)
            continue
        pts = np.concatenate([p for p, _ in window]) if preset.name == "pista" else xyz
        refl = np.concatenate([r for _, r in window]) if preset.name == "pista" else fr.points.intensity
        if preset.name == "rua":
            bev, cnt = points_to_bev(pts, refl, road, grid, z_band=preset.z_band)
        else:
            p = road.apply(pts)
            on = (p[:, 2] >= preset.z_band[0]) & (p[:, 2] <= preset.z_band[1])
            cnt = rasterize(grid, p[on, 0], p[on, 1], reduce="count")
            bev = rasterize(grid, p[on, 0], p[on, 1], np.asarray(refl, float)[on] / 255.0, "mean")
        support = cnt > 0
        cand = candidate_mask(bev, grid, CLASSICOS[principal] if preset.name == "rua" else preset.candidates,
                              support=support)
        sup_xy = mask_points(support, grid)
        lines = fit_lines(*mask_points(cand, grid), preset.fit, support=sup_xy)
        layers = [(ln.polyline(0.1), (255, 255, 0)) for ln in lines]
        texts = [f"{label}  t={ts:6.1f} s  ({acc} volta(s))"]
        if preset.name == "rua":
            cor = select_corridor(lines, preset.corridor)
            row.update(corridor_row("classico", cor))
            if a.offset_x is not None:
                o = lateral_offset(cor, a.offset_x, a.offset_sinal)
                row["classico_offset_m"] = "" if np.isnan(o) else f"{o:.3f}"
            xs = np.linspace(grid.x_min, grid.x_max, 200)
            layers.append((np.column_stack([xs, cor.center_at(xs)])[~np.isnan(cor.center_at(xs))], (255, 0, 255)))
            texts.append(f"classico: {cor.status}" + (f", largura {cor.width:.2f} m" if cor.width else ""))
            if "razao" in dets:                                  # segunda variante: só nas colunas, não no vídeo
                cand_r = candidate_mask(bev, grid, CLASSICOS["razao"], support=support)
                cor_r = select_corridor(fit_lines(*mask_points(cand_r, grid), preset.fit, support=sup_xy),
                                        preset.corridor)
                row.update(corridor_row("razao", cor_r))
                if a.offset_x is not None:
                    o = lateral_offset(cor_r, a.offset_x, a.offset_sinal)
                    row["razao_offset_m"] = "" if np.isnan(o) else f"{o:.3f}"
                texts.append(f"razao: {cor_r.status}")
            if predict is not None:
                bev_n, cnt_n = points_to_bev(pts, refl, road, grid)          # formato do treino
                lines_n = fit_lines(*mask_points(predict(bev_n), grid), preset.fit,
                                    support=mask_points(cnt_n > 0, grid))
                cor_n = select_corridor(lines_n, preset.corridor)
                row.update(corridor_row("rede", cor_n))
                if a.offset_x is not None:
                    o = lateral_offset(cor_n, a.offset_x, a.offset_sinal)
                    row["rede_offset_m"] = "" if np.isnan(o) else f"{o:.3f}"
                layers += [(ln.polyline(0.1), (0, 255, 255)) for ln in lines_n]
                c = cor_n.center_at(xs)
                layers.append((np.column_stack([xs, c])[~np.isnan(c)], (0, 255, 0)))
                texts.append(f"rede: {cor_n.status}" + (f", largura {cor_n.width:.2f} m" if cor_n.width else ""))
        else:
            lanes = track_lanes(lines, preset.corridor.width_range)
            row["faixas"] = len(lanes)
            if lanes:
                lane = lanes[0]
                row["largura_m"] = f"{lane.width:.3f}"
                xs = np.linspace(lane.x_min, lane.x_max, 100)
                layers.append((np.column_stack([xs, lane.center_at(xs)]), (255, 0, 255)))
                obj = object_in_lane(road.apply(xyz), lane)
                texts.append(f"faixa da pista: {lane.width:.3f} m (x {lane.x_min:.1f}-{lane.x_max:.1f} m)")
                if obj is not None:
                    row.update({"vpe_x_m": f"{obj.x:.3f}", "vpe_desvio_m": f"{obj.offset:+.3f}", "vpe_pontos": obj.points})
                    texts.append(f"VPE: desvio do centro {obj.offset * 100:+.1f} cm ({obj.points} pontos)")
            else:
                texts.append("faixa da pista: não encontrada")
        img = render(grid, bev, cand, layers, texts)
        if writer is None:
            writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0 / a.every,
                                     (img.shape[1], img.shape[0]))
        writer.write(img)
        if k_done % a.png_every == 0:
            cv2.imwrite(str(out / f"quadro_{k:05d}.png"), img)
        k_done += 1
        rows.append(row)
        w.writerow(row)
    fcsv.close()
    if writer is not None:
        writer.release()
    n_imu = 0
    if preset.name == "rua" and not a.sem_imu:
        imu = imu_from_pcap(str(cap))
        n_imu = len(imu["imu_us"])
        with open(out / "imu.csv", "w", newline="") as f:
            wi = csv.writer(f)
            wi.writerow(["host_s", "imu_s", "gx_dps", "gy_dps", "gz_dps", "ax_g", "ay_g", "az_g"])
            for h, u, g, ac in zip(imu["host_ns"], imu["imu_us"], imu["gyro_dps"], imu["acc_g"]):
                wi.writerow([f"{h / 1e9:.6f}", f"{u / 1e6:.6f}", *(f"{v:.4f}" for v in g), *(f"{v:.5f}" for v in ac)])

    summary = {"date": str(date.today()), "capture": str(cap), "preset": a.preset, "frames": len(rows),
               "accumulate": acc, "weights": a.weights or None, "imu_amostras": n_imu, "procedencia": prov,
               "variantes_classico": {"classico": principal, **({"razao": "razao"} if "razao" in dets else {})},
               "config": {"candidates": asdict(CLASSICOS[principal] if preset.name == "rua" else preset.candidates),
                          "fit": asdict(preset.fit), "corridor": asdict(preset.corridor), "grid": asdict(grid)}}
    if a.preset == "rua":
        for det in dets:
            st = [r.get(f"{det}_status") for r in rows if f"{det}_status" in r]
            if st:
                summary[det] = {"both": st.count("both") / len(st), "um_lado": sum(s in ("left_only", "right_only")
                                                                                   for s in st) / len(st),
                                "nenhum": st.count("none") / len(st),
                                "largura_m": [float(np.mean(v)), float(np.std(v))] if (
                                    v := [float(r[f"{det}_width"]) for r in rows if r.get(f"{det}_width")]) else None}
    else:
        wd = [float(r["largura_m"]) for r in rows if r.get("largura_m")]
        off = [float(r["vpe_desvio_m"]) for r in rows if r.get("vpe_desvio_m")]
        summary["faixa_encontrada"] = len(wd) / max(len(rows), 1)
        summary["largura_m"] = [float(np.mean(wd)), float(np.std(wd))] if wd else None
        if a.lane_width and wd:
            summary["erro_largura_m"] = float(np.mean(wd) - a.lane_width)
        summary["vpe_detectado"] = len(off) / max(len(rows), 1)
        summary["vpe_desvio_m"] = ({"media": float(np.mean(off)), "dp": float(np.std(off)),
                                    "min": float(np.min(off)), "max": float(np.max(off))} if off else None)
    json.dump(summary, open(out / "resumo.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=1, ensure_ascii=False))
    print(f"Saída: {out}/")


if __name__ == "__main__":
    main()
