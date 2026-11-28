#!/usr/bin/env python3
"""Gera comparações didáticas com dados reais e pesos locais, sem retreinar.

Uso: .venv/bin/python scripts/lane_visual_compare.py
Saída: results/lanes/visual_comparacao/{03..06}_*.png e comparacao.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
from ot128.lanes.bev import PANDAR128_GRID as GRID
from ot128.lanes.classic import CLASSICOS, CandidateConfig, band_thresholds, candidate_mask, local_background
from ot128.lanes.geometry import CorridorConfig, FitConfig, fit_lines, mask_points, select_corridor
from ot128.lanes.metrics import cell_counts, prf
from ot128.lanes.net import LaneUNet, make_input
from ot128.lanes.pandar128 import iter_local_frames, load_frame, load_polylines

TP, FP, FN = "#43e58b", "#ff665e", "#69aaff"
CURVE, GT, CENTER = "#4ce8ef", "#ffdb66", "#f58bfa"
BG, INK = "#0c1623", "#17283f"
REFL = LinearSegmentedColormap.from_list("laser", ["#253346", "#f7faff"])
REFL.set_bad(BG)
CASES = (
    ("seco", "Seco", "Veh01_20230208_105703_008", 20),
    ("chuva", "Chuva", "Veh01_20231019_114352_021", 320),
    ("urbano", "Urbano: a rede também perde pintura", "Veh01_20231110_131951_005", 160),
)


def backdrop(ax, bev, title, limits=(0, 40, -15, 15)):
    pt, pl = GRID.pad[0][0], GRID.pad[1][0]
    h, w = GRID.core_shape
    core = bev[pt:pt + h, pl:pl + w]
    im = ax.imshow(np.ma.masked_where(core <= 0, core), cmap=REFL, vmin=0, vmax=0.8,
                   extent=(0, 40, -15, 15), interpolation="nearest", origin="upper")
    ax.set(xlim=limits[:2], ylim=limits[2:], xlabel="Distância à frente (m)", ylabel="Esquerda + / direita − (m)")
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12, color=INK)
    ax.set_facecolor(BG)
    ax.tick_params(labelsize=9, colors=INK)
    return im


def dots(ax, mask, color, size=4):
    x, y = mask_points(mask, GRID)
    ax.scatter(x, y, s=size, c=color, linewidths=0, rasterized=True)


def errors(ax, mask, label):
    dots(ax, mask & label, TP)
    dots(ax, mask & ~label, FP)
    dots(ax, ~mask & label, FN, 5)


def geometry(mask, bev):
    lines = fit_lines(*mask_points(mask, GRID), FitConfig(), support=mask_points(bev > 0, GRID))
    # Sem extensão extra: a figura distingue máscara e curva ajustada; não aumenta o alcance observado.
    return lines, select_corridor(lines, CorridorConfig(extend_m=0.0))


def draw_geometry(ax, lines, corridor, polys):
    for p in polys:
        ax.plot(p[:, 0], p[:, 1], color=GT, ls=(0, (5, 4)), lw=1.5)
    for line in lines:
        q = line.polyline(0.1)
        ax.plot(q[:, 0], q[:, 1], color=CURVE, lw=1.8)
    x = np.linspace(0, 40, 401)
    ax.plot(x, corridor.center_at(x), color=CENTER, lw=2.4)


def counts(mask, truth):
    tp, fp, fn = map(int, cell_counts(mask, truth))
    p, r, f1 = prf(tp, fp, fn)
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=f1)


def caption(ax, text):
    ax.text(0, -0.23, text, transform=ax.transAxes, va="top", fontsize=10, color=INK)


def comparison(path, title, trace, k, bev, label, polys, classic, net, cg, ng):
    fig, axs = plt.subplots(2, 3, figsize=(18, 11.4), facecolor="#f5f7fb")
    fig.subplots_adjust(left=.055, right=.98, top=.83, bottom=.19, wspace=.24, hspace=.73)
    fig.suptitle(f"A mesma cena, dois detectores | {title}", x=.055, y=.98, ha="left",
                 fontsize=23, weight="bold", color=INK)
    fig.text(.055, .925, f"Pandar128 • teste • {trace} • quadro {k}\n"
             "A entrada é refletividade do laser. As cores de erro usam a anotação só para avaliar.",
             fontsize=11, color=INK, linespacing=1.5, va="top")
    backdrop(axs[0, 0], bev, "1. Entrada comum: mapa visto de cima")
    caption(axs[0, 0], "Claro = retorno mais forte. Escuro = retorno fraco.\nFundo azul-escuro = célula sem retorno positivo.")
    for ax, mask, name in [(axs[0, 1], classic, "2. Clássico: regras fixas"),
                           (axs[0, 2], net, "3. Rede: pesos treinados")]:
        backdrop(ax, bev * .4, name)
        errors(ax, mask, label)
        c = counts(mask, label)
        caption(ax, f"Acertos {c['tp']} | falsos alarmes {c['fp']} | perdidas {c['fn']}\n"
                    f"Precisão neste quadro: {c['precision']:.0%} • revocação: {c['recall']:.0%}")
    backdrop(axs[1, 0], bev * .4, "4. Referência: pintura anotada")
    dots(axs[1, 0], label, TP)
    for p in polys:
        axs[1, 0].plot(p[:, 0], p[:, 1], color=GT, ls=(0, (5, 4)), lw=1.5)
    caption(axs[1, 0], "Verde: células anotadas como tinta.\nAmarelo tracejado: polilinhas da referência.")
    for ax, (lines, cor), name in [(axs[1, 1], cg, "5. Clássico → curvas e centro"),
                                   (axs[1, 2], ng, "6. Rede → curvas e centro")]:
        backdrop(ax, bev * .4, name)
        draw_geometry(ax, lines, cor, polys)
        status = {"both": "dois limites", "none": "nenhum limite", "left_only": "só esquerda", "right_only": "só direita"}[cor.status]
        caption(ax, f"{len(lines)} curvas aceitas • corredor: {status}.\nMesma geometria nos dois; sem extensão adicional.")
    legend = [Patch(color=TP, label="Acerto de tinta"), Patch(color=FP, label="Marcou onde não era tinta"),
              Patch(color=FN, label="Tinta que deixou passar"), Line2D([], [], color=CURVE, lw=2, label="Curva prevista"),
              Line2D([], [], color=GT, lw=2, ls="--", label="Curva anotada"),
              Line2D([], [], color=CENTER, lw=2, label="Centro previsto")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .015), ncol=3, frameon=False, fontsize=11)
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def steps(path, bev, label, classic, prob, net):
    cfg = CandidateConfig()
    thr = band_thresholds(bev, GRID, cfg)
    above = (bev > 0) & (bev >= np.where(np.isnan(thr), np.inf, thr)[None, :])
    bg = local_background(bev, GRID, cfg)
    ratio = np.divide(bev, bg, out=np.zeros_like(bev), where=bg > 0)
    fig, axs = plt.subplots(2, 3, figsize=(18, 11.4), facecolor="#f5f7fb")
    fig.subplots_adjust(left=.055, right=.98, top=.83, bottom=.19, wspace=.28, hspace=.73)
    fig.suptitle("Onde a decisão muda: regras × rede", x=.055, y=.98, ha="left",
                 fontsize=24, weight="bold", color=INK)
    fig.text(.055, .925, "Mesmo quadro de chuva • recorte visual de 0–30 m × ±12 m • parâmetros originais preservados\n"
             "Linha superior: seleção clássica. Linha inferior: saída aprendida e preparação da rede.",
             fontsize=11, color=INK, linespacing=1.5, va="top")
    lim = (0, 30, -12, 12)
    backdrop(axs[0, 0], bev, "A. Refletividade recebida", lim)
    caption(axs[0, 0], "O algoritmo recebe os valores numéricos.\nO contraste da figura serve apenas à visualização.")
    backdrop(axs[0, 1], bev * .4, "B. Acima do fundo por distância", lim)
    dots(axs[0, 1], above, "#ffd45a")
    caption(axs[0, 1], "Faixas de 2 m: mediana + 1,5 × 1,4826 × MAD;\nlimiar mínimo 0,05. Amarelo = passou nesta regra.")
    backdrop(axs[0, 2], bev * .4, "C. Também ≥1,4 × média local", lim)
    errors(axs[0, 2], classic, label)
    caption(axs[0, 2], "Janela local 1 m à frente × 2 m na lateral.\nResultado final das regras: ainda há falsos alarmes.")
    # Probabilidade é a saída observável da rede; não é uma explicação dos pesos nem um mapa de atenção.
    pt, pl = GRID.pad[0][0], GRID.pad[1][0]
    h, w = GRID.core_shape
    core = np.ma.masked_where(bev[pt:pt+h, pl:pl+w] <= 0, prob[pt:pt+h, pl:pl+w])
    backdrop(axs[1, 0], bev * 0, "D. Rede: valor entre 0 e 1", lim)
    cm = plt.get_cmap("magma").copy()
    cm.set_bad(BG)
    im = axs[1, 0].imshow(core, extent=(0, 40, -15, 15), origin="upper", cmap=cm,
                         vmin=0, vmax=1, interpolation="nearest")
    rr, cc = np.nonzero((bev > 0) & (prob >= .2))
    px, py = GRID.to_metric(rr, cc)
    axs[1, 0].scatter(px, py, c=prob[rr, cc], cmap=cm, vmin=0, vmax=1, s=4, linewidths=0)
    cb = fig.colorbar(im, ax=axs[1, 0], fraction=.035, pad=.025)
    cb.set_label("Saída sigmoid", fontsize=9)
    caption(axs[1, 0], "Claro = a rede atribuiu maior valor à classe tinta.\nMostrado só onde há retorno; não é mapa de atenção.")
    backdrop(axs[1, 1], bev * .4, "E. Rede: valor ≥0,5 + retorno", lim)
    errors(axs[1, 1], net, label)
    caption(axs[1, 1], "A rede reduz muito os falsos alarmes deste quadro.\nAs células azuis mostram que ela ainda perde tinta.")
    ax = axs[1, 2]
    ax.axis("off")
    ax.text(0, .98, "F. Depois, o caminho é comum", fontsize=13, weight="bold", color=INK, va="top")
    ax.text(0, .82, "Máscara do clássico OU da rede\n               ↓\nAgrupar pontos e ajustar curvas\n               ↓\nExigir evidência ≥30% junto à curva\n               ↓\nUnir traços compatíveis\n               ↓\nEscolher esquerda, direita e centro", fontsize=13, color=INK, va="top", linespacing=1.35)
    ax.text(0, -.12, "A rede recebe dois canais: refletividade + onde há retorno.\nA anotação não entra na inferência dos detectores.", fontsize=10, color=INK, va="top")
    fig.legend(handles=[Patch(color=TP, label="Acerto"), Patch(color=FP, label="Falso alarme"),
                        Patch(color=FN, label="Tinta perdida")], loc="lower center", ncol=3,
               frameon=False, fontsize=12, bbox_to_anchor=(.5, .025))
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return {"above_distance_threshold": int(above.sum()), "classic_candidates": int(classic.sum()),
            "net_candidates": int(net.sum()), "local_ratio_max": float(ratio.max())}


def check_saved_counts(folder, trace, k, actual):
    path = folder / "frames.csv"
    if not path.exists():
        return "CSV anterior indisponível"
    with path.open() as f:
        row = next(r for r in csv.DictReader(f) if r["trace"] == trace and int(r["k"]) == k)
    for key in ("tp", "fp", "fn"):
        if actual[key] != int(row[f"cell_{key}"]):
            raise AssertionError(f"{path}: {trace}/{k}: {key} diverge da avaliação salva")
    return "TP/FP/FN idênticos ao CSV da avaliação salva"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=WS / "data/public/pandar128")
    ap.add_argument("--weights", type=Path, default=WS / "data/models/lanes/unet_r18_v1.pt")
    ap.add_argument("--out", type=Path, default=WS / "results/lanes/visual_comparacao")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--classico", choices=sorted(CLASSICOS), default="absoluto",
                    help="variante do tradicional nas comparações (a figura de etapas, 06, só sai com razao)")
    a = ap.parse_args()
    cfg = CLASSICOS[a.classico]
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    ck = torch.load(a.weights, weights_only=True, map_location="cpu")
    model = LaneUNet(pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(a.device).eval()
    frames = {(fr.trace, fr.k): fr for fr in iter_local_frames(a.data, splits=("test",))}
    report = {"dataset": "Pandar128", "split": "test", "device": a.device,
              "weights_sha256": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
              "classico": a.classico, "candidate_config": asdict(cfg), "fit_config": asdict(FitConfig()),
              "corridor_config": asdict(CorridorConfig(extend_m=0)), "frames": []}
    for i, (tag, title, trace, k) in enumerate(CASES, start=3):
        bev, raw_label = load_frame(frames[(trace, k)])
        label = raw_label > 0
        polys = load_polylines(a.data, "test", trace)[k]
        classic = candidate_mask(bev, GRID, cfg)
        with torch.inference_mode(), torch.autocast(a.device, dtype=torch.float16, enabled=a.device == "cuda"):
            logits = model(torch.from_numpy(make_input(bev))[None].to(a.device))
            prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        net = (prob >= .5) & (bev > 0)
        assert not (classic & ~(bev > 0)).any() and not (net & ~(bev > 0)).any()
        cg, ng = geometry(classic, bev), geometry(net, bev)
        c, n = counts(classic, label), counts(net, label)
        check = {"classic": check_saved_counts(WS / "results/lanes/estudo1_final" / f"classico_{a.classico}", trace, k, c),
                 "net": check_saved_counts(WS / "results/lanes/estudo1_final/rede", trace, k, n)}
        name = f"{i:02d}_comparacao_{tag}.png"
        comparison(a.out / name, title, trace, k, bev, label, polys, classic, net, cg, ng)
        row = dict(trace=trace, k=k, image=name, classic=c, net=n, checks=check,
                   classic_lines=len(cg[0]), net_lines=len(ng[0]),
                   classic_corridor=cg[1].status, net_corridor=ng[1].status)
        if tag == "chuva" and a.classico == "razao":   # as etapas desenhadas são as da variante por razão
            row["steps"] = steps(a.out / "06_passos_classico_rede.png", bev, label, classic, prob, net)
        report["frames"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (a.out / "comparacao.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
