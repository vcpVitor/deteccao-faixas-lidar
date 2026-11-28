#!/usr/bin/env python3
"""Avalia um detector de faixas nos quadros baixados do Pandar128 (ver scripts/pandar128_fetch.py).

Detectores:
  classic : limiar adaptativo de refletividade + agrupamento/curvas (ot128.lanes.classic e .geometry)
  net     : segmentação aprendida (pesos de scripts/lane_train.py) + a mesma geometria

Métricas por trajeto e no total:
  - células: precisão/revocação/F1 da pintura (rótulo > 0) — o rótulo só existe onde há retorno;
  - IAM-F1: polilinhas previstas × anotadas, tolerância lateral de 0,2 m (reamostradas a cada 0,1 m);
  - corredor: limites esquerdo/direito do veículo e centro, por distância: disponibilidade, acerto (≤ 0,2 m),
    erro p50/p95 sobre todas as previsões e sucesso conjunto (os dois limites certos no quadro), comparando com o
    corredor obtido das polilinhas anotadas pela mesma regra.
Cada saída grava a procedência (commit, árvore suja, SHA-256 do diff e do código: ot128.provenance).

Uso:
  .venv/bin/python scripts/lane_eval_pandar128.py --splits test
  .venv/bin/python scripts/lane_eval_pandar128.py --splits train --every 3 --tune     # ajuste do clássico
"""
from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import sys
import time
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.lanes.bev import PANDAR128_GRID  # noqa: E402
from ot128.lanes.classic import CandidateConfig, candidate_mask  # noqa: E402
from ot128.lanes.geometry import (  # noqa: E402
    CorridorConfig, FitConfig, LaneLine, fit_lines, mask_points, select_corridor,
)
from ot128.lanes.metrics import cell_counts, corridor_errors, iam_counts, prf  # noqa: E402
from ot128.lanes.pandar128 import iter_local_frames, load_frame, load_polylines  # noqa: E402
from ot128.provenance import provenance  # noqa: E402

ROOT = WS / "data/public/pandar128"
CODE = ("ot128/lanes/*.py", "scripts/lane_eval_pandar128.py")
STATIONS = (5.0, 10.0, 15.0, 20.0, 30.0)
TOL_M = 0.20        # acerto de um limite (tolerância do protocolo, 07 v0.2)
TOL2_M = 0.50       # tolerância secundária, só para comparação com versões anteriores


def frames_with_data(splits, every, traces=None):
    polys = {}
    out = []
    for i, fr in enumerate(iter_local_frames(ROOT, splits=tuple(splits), traces=traces)):
        if i % every:
            continue
        key = (fr.split, fr.trace)
        if key not in polys:
            polys[key] = load_polylines(ROOT, fr.split, fr.trace)
        gt = polys[key][fr.k] if fr.k < len(polys[key]) else []
        out.append((fr, gt))
    return out


def run_frame(bev, label, gt_polys, predict, fit_cfg, cor_cfg):
    t0 = time.perf_counter()
    mask = predict(bev)
    t1 = time.perf_counter()
    lines = fit_lines(*mask_points(mask, PANDAR128_GRID), fit_cfg, support=mask_points(bev > 0, PANDAR128_GRID))
    t2 = time.perf_counter()
    pred_polys = [ln.polyline(0.5) for ln in lines]
    gt_lines = [LaneLine.from_polyline(p) for p in gt_polys if len(p) >= 2]
    cell = cell_counts(mask, label > 0)
    iam = iam_counts(pred_polys, gt_polys, tau=0.2, step=0.1, x_range=(0.0, 40.0))
    # a anotação já liga os traços; só a previsão recebe a extensão sobre vãos
    pc, gc = select_corridor(lines, cor_cfg), select_corridor(gt_lines, replace(cor_cfg, extend_m=0.0))
    ce = corridor_errors(pc, gc, STATIONS)
    return {"cell": cell, "iam": iam, "cor": ce, "pred_status": pc.status, "gt_status": gc.status,
            "t_mask_ms": (t1 - t0) * 1e3, "t_fit_ms": (t2 - t1) * 1e3, "lines": lines, "mask": mask,
            "pred_cor": pc, "gt_cor": gc}


def corredor_json(cor):
    """Limites do corredor em formato serializável (polilinha no trecho válido, já com a extensão)."""
    def lado(line):
        if line is None:
            return None
        xs = np.arange(line.x_min - cor.extend_m, line.x_max + cor.extend_m + 1e-9, 0.5)
        return {"x_obs": [round(line.x_min, 3), round(line.x_max, 3)],
                "xy": np.column_stack([xs, line.y_at(xs)]).round(3).tolist()}
    return {"status": cor.status, "largura_m": None if cor.width is None else round(cor.width, 3),
            "extensao_m": cor.extend_m, "esquerdo": lado(cor.left), "direito": lado(cor.right)}


def resumo_trajeto(rows):
    """Resumo de um trajeto: métricas gerais e o centro do corredor a 10 m (para a análise por cenário)."""
    sm = summarize(rows)
    return {**{k: v for k, v in sm.items() if k != "corridor"}, "centro_10m": sm["corridor"]["10m"]["center"]}


def tune_row(config: dict, s: dict) -> dict:
    """Linha da busca em grade (--tune): critério IAM-F1, com F1 por célula e sucesso conjunto a 10 m ao lado."""
    return {"config": config, "iam_f1": s["iam_f1"], "cell_f1": s["cell_f1"],
            "center_sucesso@10m": s["corridor"]["10m"]["center"]["sucesso_conjunto"]}


def frame_columns() -> list[str]:
    """Colunas de frames.csv. As do corredor, por estação, permitem refazer disponibilidade, acerto e sucesso
    conjunto quadro a quadro (ex.: intervalos de confiança por bootstrap em scripts/lane_bootstrap.py)."""
    cols = ["split", "trace", "k", "cell_tp", "cell_fp", "cell_fn", "iam_tp", "iam_fp", "iam_fn",
            "pred_status", "gt_status", "center_err_10m", "t_mask_ms", "t_fit_ms"]
    for st in STATIONS:
        cols += [f"gt_left_{st:g}m", f"gt_right_{st:g}m", f"err_left_{st:g}m", f"err_right_{st:g}m",
                 f"err_center_{st:g}m"]
    return cols


def frame_row(fr, res) -> list:
    def e(v):
        return "" if np.isnan(v) else f"{v:.3f}"

    c = res["cor"]
    row = [fr.split, fr.trace, fr.k, *res["cell"], *res["iam"], res["pred_status"], res["gt_status"],
           f"{c.center[1]:.3f}", f"{res['t_mask_ms']:.1f}", f"{res['t_fit_ms']:.1f}"]
    for j in range(len(STATIONS)):
        row += [int(c.gt_left[j]), int(c.gt_right[j]), e(c.left[j]), e(c.right[j]), e(c.center[j])]
    return row


def summarize(rows):
    """Agrega linhas por quadro em métricas de célula, IAM e corredor."""
    s = {}
    tp, fp, fn = (sum(r["cell"][i] for r in rows) for i in range(3))
    s["cell_precision"], s["cell_recall"], s["cell_f1"] = prf(tp, fp, fn)
    tp, fp, fn = (sum(r["iam"][i] for r in rows) for i in range(3))
    s["iam_precision"], s["iam_recall"], s["iam_f1"] = prf(tp, fp, fn)
    # Corredor, por estação. Definições separadas (auditoria 14 §3.1):
    #   disponibilidade = há previsão do limite onde a anotação tem o limite (sem olhar o erro);
    #   acerto          = previsão a até TOL_M da anotação (ausência de previsão conta como erro);
    #   erro p50/p95    = sobre TODAS as previsões disponíveis, sem descartar erros grandes;
    #   sucesso conjunto = os dois limites certos no mesmo quadro, entre os quadros com os dois anotados.
    cor = {}
    for j, st in enumerate(STATIONS):
        d = {}
        for side in ("left", "right"):
            gt_has = np.array([getattr(r["cor"], f"gt_{side}")[j] for r in rows])
            pred_has = np.array([getattr(r["cor"], f"pred_{side}")[j] for r in rows])
            err = np.array([getattr(r["cor"], side)[j] for r in rows])
            disp = gt_has & pred_has
            n = int(gt_has.sum())
            d[side] = {"gt_frames": n,
                       "disponibilidade": float(disp.sum() / n) if n else None,
                       "acerto": float((disp & (err <= TOL_M)).sum() / n) if n else None,
                       "acerto_0.5m": float((disp & (err <= TOL2_M)).sum() / n) if n else None,
                       "previsao_sem_anotacao": int((pred_has & ~gt_has).sum()),
                       "err_p50_m": float(np.median(err[disp])) if disp.any() else None,
                       "err_p95_m": float(np.percentile(err[disp], 95)) if disp.any() else None}
        gl = np.array([r["cor"].gt_left[j] for r in rows])
        gr = np.array([r["cor"].gt_right[j] for r in rows])
        el = np.nan_to_num(np.array([r["cor"].left[j] for r in rows]), nan=np.inf)
        er = np.nan_to_num(np.array([r["cor"].right[j] for r in rows]), nan=np.inf)
        ce = np.array([r["cor"].center[j] for r in rows])
        gt_both = gl & gr
        n = int(gt_both.sum())
        pred_both = gt_both & np.isfinite(ce)
        sucesso = gt_both & (el <= TOL_M) & (er <= TOL_M)
        d["center"] = {"gt_frames": n,
                       "disponibilidade": float(pred_both.sum() / n) if n else None,
                       "sucesso_conjunto": float(sucesso.sum() / n) if n else None,
                       "err_p50_m": float(np.median(ce[pred_both])) if pred_both.any() else None,
                       "err_p95_m": float(np.percentile(ce[pred_both], 95)) if pred_both.any() else None}
        cor[f"{st:g}m"] = d
    s["corridor"] = cor
    s["frames"] = len(rows)
    s["t_mask_ms_p50"] = float(np.median([r["t_mask_ms"] for r in rows]))
    s["t_fit_ms_p50"] = float(np.median([r["t_fit_ms"] for r in rows]))
    s["t_fit_ms_p95"] = float(np.percentile([r["t_fit_ms"] for r in rows], 95))
    return s


def overlay(path, fr, bev, label, res, gt_polys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = PANDAR128_GRID
    fig, ax = plt.subplots(figsize=(12, 9))
    x0, y1 = g.to_metric(0, 0)
    x1, y0 = g.to_metric(g.shape[0] - 1, g.shape[1] - 1)
    ext = (x0 - g.cell / 2, x1 + g.cell / 2, y0 - g.cell / 2, y1 + g.cell / 2)
    ax.imshow(np.where(bev > 0, bev, np.nan), cmap="gray", vmin=0, vmax=0.8, extent=ext, interpolation="nearest")
    r, c = np.nonzero(label > 0)
    lx, ly = g.to_metric(r, c)
    ax.scatter(lx, ly, s=1.5, c="lime", label="rótulo (pintura)")
    r, c = np.nonzero(res["mask"])
    mx, my = g.to_metric(r, c)
    ax.scatter(mx, my, s=1.0, c="red", alpha=0.6, label="candidatos")
    for p in gt_polys:
        ax.plot(p[:, 0], p[:, 1], "--", c="gold", lw=1.2)
    for ln in res["lines"]:
        q = ln.polyline(0.5)
        ax.plot(q[:, 0], q[:, 1], c="cyan", lw=1.5)
    xs = np.linspace(0, 40, 161)
    yl, yr = res["pred_cor"].bounds_at(xs)
    ax.plot(xs, 0.5 * (yl + yr), c="magenta", lw=2, label="centro previsto")
    ax.set_xlim(0, 40)
    ax.set_ylim(-12, 12)
    ax.set_xlabel("x à frente (m)")
    ax.set_ylabel("y à esquerda (m)")
    ax.set_title(f"{fr.trace} k={fr.k} | corredor previsto: {res['pred_status']} | anotado: {res['gt_status']}")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def make_predictor(a):
    if a.detector == "classic":
        cfg = CandidateConfig(**json.loads(a.classic)) if a.classic else CandidateConfig()
        return (lambda bev: candidate_mask(bev, PANDAR128_GRID, cfg)), {"candidate": asdict(cfg)}
    from ot128.lanes.net import load_predictor
    pred, info = load_predictor(a.weights, device=a.device, threshold=a.threshold)
    return pred, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--every", type=int, default=1, help="usa 1 a cada N quadros baixados")
    ap.add_argument("--detector", choices=("classic", "net"), default="classic")
    ap.add_argument("--classic", default="", help='JSON com campos de CandidateConfig, ex.: \'{"t_min": 0.5}\'')
    ap.add_argument("--weights", default="", help="pesos da rede (detector net)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tune", action="store_true", help="busca em grade do clássico (IAM-F1) nos quadros escolhidos")
    ap.add_argument("--grid", default='{"k_mad": [1.5, 2.0, 3.0], "ratio_min": [1.4, 1.7, 2.0], '
                                      '"t_min": [0.05], "c_min": [0.0]}',
                    help="grade da busca: JSON {campo de CandidateConfig: [valores]}")
    ap.add_argument("--tune-name", default="tuning", help="nome do JSON da busca")
    ap.add_argument("--overlays", type=int, default=6, help="quantas figuras de exemplo salvar")
    ap.add_argument("--extend", type=float, default=0.0,
                    help="metros em que o modelo de cada limite vale além do trecho observado")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    prov = provenance(WS, CODE)          # no início: mudanças feitas durante a execução não entram no registro

    frames = frames_with_data(a.splits, a.every)
    frames = [(fr, gt) for fr, gt in frames]
    fit_cfg, cor_cfg = FitConfig(), CorridorConfig(extend_m=a.extend)
    tag = "_".join(a.splits) + (f"_ext{a.extend:g}m" if a.extend else "")
    out = Path(a.out) if a.out else WS / f"results/lanes/pandar128_{a.detector}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    data = [(fr, gt, *load_frame(fr)) for fr, gt in frames]
    data = [d for d in data if (d[2] > 0).any()]          # quadros sem nenhum retorno (ex.: k = 0) ficam fora
    print(f"{len(data)} quadros com retorno de {len(frames)} ({tag}, 1 a cada {a.every})")

    if a.tune:
        grid = json.loads(a.grid)
        results = []
        for vals in itertools.product(*grid.values()):
            cfg = replace(CandidateConfig(), **dict(zip(grid, vals)))
            rows = [run_frame(bev, lab, gt, lambda b, c=cfg: candidate_mask(b, PANDAR128_GRID, c), fit_cfg, cor_cfg)
                    for _, gt, bev, lab in data]
            results.append(tune_row(dict(zip(grid, vals)), summarize(rows)))
            print(json.dumps(results[-1]), flush=True)
        results.sort(key=lambda r: -r["iam_f1"])
        json.dump({"date": str(date.today()), "splits": a.splits, "every": a.every, "grid": grid,
                   "procedencia": prov, "results": results}, open(out / f"{a.tune_name}.json", "w"), indent=1)
        print("melhor:", results[0])
        return

    predict, info = make_predictor(a)
    rows, per_trace = [], {}
    pick = set(np.linspace(0, len(data) - 1, a.overlays).astype(int).tolist()) if a.overlays else set()
    pred_out = gzip.open(out / "predicoes.jsonl.gz", "wt", encoding="utf-8")
    with open(out / "frames.csv", "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(frame_columns())
        for i, (fr, gt, bev, lab) in enumerate(data):
            res = run_frame(bev, lab, gt, predict, fit_cfg, cor_cfg)
            rows.append(res)
            per_trace.setdefault(fr.trace, []).append(res)
            w.writerow(frame_row(fr, res))
            if i in pick:
                overlay(out / f"{fr.trace}_{fr.k}.png", fr, bev, lab, res, gt)
            pred_out.write(json.dumps({"split": fr.split, "trace": fr.trace, "k": fr.k,
                                       "linhas": [ln.polyline(0.5).round(3).tolist() for ln in res["lines"]],
                                       "corredor_previsto": corredor_json(res["pred_cor"]),
                                       "corredor_anotado": corredor_json(res["gt_cor"])}) + "\n")
    pred_out.close()
    summary = {"date": str(date.today()), "detector": a.detector, "splits": a.splits, "every": a.every,
               "definicoes": {"tolerancia_m": TOL_M, "erro": "sobre todas as previsões disponíveis",
                              "disponibilidade": "previsão existe onde a anotação existe, sem olhar o erro",
                              "sucesso_conjunto": "os dois limites a até a tolerância; sem previsão = insucesso"},
               "commit": prov["commit"], "procedencia": prov,
               "config": {**info, "fit": asdict(fit_cfg), "corridor": asdict(cor_cfg)},
               "total": summarize(rows),
               "per_trace": {t: resumo_trajeto(r) for t, r in sorted(per_trace.items())}}
    json.dump(summary, open(out / "summary.json", "w"), indent=1, ensure_ascii=False)
    t = summary["total"]
    print(f"células: P={t['cell_precision']:.3f} R={t['cell_recall']:.3f} F1={t['cell_f1']:.3f} | "
          f"IAM: P={t['iam_precision']:.3f} R={t['iam_recall']:.3f} F1={t['iam_f1']:.3f}")
    def f(v, fmt=".2f"):
        return "—" if v is None else format(v, fmt)

    for st, d in t["corridor"].items():
        c = d["center"]
        print(f"  {st}: limites disp. {f(d['left']['disponibilidade'])}/{f(d['right']['disponibilidade'])} "
              f"acerto {f(d['left']['acerto'])}/{f(d['right']['acerto'])} | centro disp. {f(c['disponibilidade'])} "
              f"sucesso conjunto {f(c['sucesso_conjunto'])} erro p50/p95 {f(c['err_p50_m'], '.3f')}/{f(c['err_p95_m'], '.3f')} m")
    for tr, s in summary["per_trace"].items():
        print(f"  {tr}: IAM-F1={s['iam_f1']:.3f} células F1={s['cell_f1']:.3f} "
              f"sucesso 10 m={s['centro_10m']['sucesso_conjunto']} ({s['frames']} quadros)")
    print(f"tempo p50: máscara {t['t_mask_ms_p50']:.1f} ms, geometria {t['t_fit_ms_p50']:.1f} ms | saída: {out}")


if __name__ == "__main__":
    main()
