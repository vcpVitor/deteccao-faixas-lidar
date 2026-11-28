#!/usr/bin/env python3
"""Figuras do TCC no formato final: PDF vetorial na largura útil da página (455 pt), fonte Latin Modern, vírgula
decimal e cores conferidas para daltonismo. Cada figura sai com um JSON ao lado (dados de origem e procedência).

Cores fixas em todas as figuras:
  métodos  — rede azul #2a78d6, variante absoluta laranja #eb6834, variante por razão verde-água #1baf7a;
  células  — acerto verde #008300, falso positivo magenta #d55181, pintura perdida cinza #77756e.
(validadas com o validate_palette do kit de visualização: nenhum par abaixo de ΔE 9 em simulação de daltonismo)

Uso:
  .venv/bin/python scripts/tcc_figuras.py                 # todas
  .venv/bin/python scripts/tcc_figuras.py --so curvas     # só algumas (nomes separados por vírgula)
Saída: results/figuras_tcc/<nome>.pdf e <nome>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator
import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.provenance import provenance  # noqa: E402

LARGURA = 455.0 / 72.27            # polegadas: \textwidth do modelo FGA
TINTA, TINTA2, APAGADA = "#0b0b0b", "#52514e", "#898781"
GRADE, EIXO = "#e1e0d9", "#c3c2b7"
REDE, ABSOLUTO, RAZAO = "#2a78d6", "#eb6834", "#1baf7a"
ACERTO, FALSO, PERDIDA = "#008300", "#d55181", "#77756e"
SAIDA = WS / "results/figuras_tcc"


def estilo():
    plt.rcParams.update({
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{lmodern}"
                        r"\usepackage{amsmath}",
        "font.family": "serif",
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "text.color": TINTA, "axes.labelcolor": TINTA, "axes.titlecolor": TINTA,
        "axes.edgecolor": EIXO, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRADE, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "axes.titlelocation": "left", "axes.titlepad": 6,
        "xtick.color": EIXO, "ytick.color": EIXO, "xtick.labelcolor": TINTA2, "ytick.labelcolor": TINTA2,
        "xtick.major.size": 3, "ytick.major.size": 0, "xtick.major.width": 0.6,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False,
    })


def margens(fig, esq=0.42, dir=0.05, inf=0.40, sup=0.24, wspace=None, hspace=None):
    """Margens em polegadas. Sem recorte automático, o PDF sai com a largura exata da página e as letras ficam no
    tamanho definido aqui quando a figura entra com width=\\textwidth."""
    w, h = fig.get_size_inches()
    fig.subplots_adjust(left=esq / w, right=1 - dir / w, bottom=inf / h, top=1 - sup / h, wspace=wspace, hspace=hspace)


def num(v: float, casas: int = 2) -> str:
    """Número em português, para o texto LaTeX das figuras (vírgula decimal, sinal de menos de verdade)."""
    s = f"{abs(v):.{casas}f}".replace(".", "{,}")
    return f"$-${s}" if v < 0 else s


def eixo_decimal(ax, eixo: str = "y", casas: int = 2):
    f = FuncFormatter(lambda v, _: num(v, casas))
    (ax.yaxis if eixo == "y" else ax.xaxis).set_major_formatter(f)


def _sem_nan(v):
    if isinstance(v, dict):
        return {k: _sem_nan(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_sem_nan(x) for x in v]
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def salvar(fig, nome: str, dados: dict, codigo=("scripts/tcc_figuras.py", "scripts/tcc_resumo.py",
                                               "scripts/lane_eval_pandar128.py", "ot128/lanes/*.py")):
    SAIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA / f"{nome}.pdf", dpi=600)
    plt.close(fig)
    info = {"figura": f"{nome}.pdf", "data": date.today().isoformat(), **dados,
            "procedencia": provenance(WS, codigo)}
    texto = json.dumps(_sem_nan(info), ensure_ascii=False, indent=2, allow_nan=False)
    (SAIDA / f"{nome}.json").write_text(texto + "\n", encoding="utf-8")
    print(f"{SAIDA / nome}.pdf")


# ----------------------------------------------------------------------------------------------------------------
# Treino da rede
# ----------------------------------------------------------------------------------------------------------------

def fig_curvas():
    origem = WS / "results/lanes/pc_lab_20261015/train_unet_r18_v1.json"
    hist = json.loads(origem.read_text())["history"]
    ep = np.array([h["epoch"] for h in hist])
    perda_t = np.array([h["train_loss"] for h in hist])
    perda_v = np.array([h["val"]["loss"] for h in hist])
    f1_v = np.array([h["val"]["f1"] for h in hist])
    melhor = int(ep[np.argmax(f1_v)])

    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 2.45))
    margens(fig, esq=0.40, dir=0.04, wspace=0.40)
    for ax in (a, b):
        ax.set_xlim(0.5, 12.9)
        ax.xaxis.set_major_locator(FixedLocator(range(1, 13)))
        ax.set_xlabel("Época")
        ax.axvline(melhor, color=APAGADA, lw=0.7, ls=(0, (3, 2)), zorder=1)
    kw = dict(marker="o", ms=4.2, mec="white", mew=0.8, clip_on=False, zorder=3)
    a.plot(ep, perda_t, color=APAGADA, **kw)
    a.plot(ep, perda_v, color=REDE, **kw)
    a.set_ylim(0.15, 0.47)
    a.yaxis.set_major_locator(MultipleLocator(0.05))
    eixo_decimal(a)
    a.set_title("Perda (BCE + Dice)")
    a.annotate("treino", (ep[-1], perda_t[-1]), xytext=(6, 0), textcoords="offset points",
               va="center", fontsize=9, color=TINTA2, annotation_clip=False)
    a.annotate("validação", (ep[-1], perda_v[-1]), xytext=(6, 0), textcoords="offset points",
               va="center", fontsize=9, color=TINTA2, annotation_clip=False)

    b.plot(ep, f1_v, color=REDE, **kw)
    i = melhor - 1
    b.plot([melhor], [f1_v[i]], marker="o", ms=8.5, mfc="none", mec=TINTA, mew=0.9, zorder=4, clip_on=False)
    b.annotate(f"época escolhida ({melhor})\nF1 = {num(f1_v[i])}", (melhor, f1_v[i]), xytext=(0, -34),
               textcoords="offset points", ha="center", va="top", fontsize=9, color=TINTA2, linespacing=1.3,
               bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"),
               arrowprops=dict(arrowstyle="-", color=APAGADA, lw=0.6, shrinkA=0, shrinkB=5))
    b.set_ylim(0.70, 0.82)
    b.yaxis.set_major_locator(MultipleLocator(0.04))
    eixo_decimal(b)
    b.set_title("F1 por célula na validação")
    salvar(fig, "curvas_treino", {
        "origem": str(origem.relative_to(WS)), "epocas": ep.tolist(), "perda_treino": perda_t.tolist(),
        "perda_validacao": perda_v.tolist(), "f1_validacao": f1_v.tolist(), "epoca_escolhida": melhor})


# ----------------------------------------------------------------------------------------------------------------
# Quadros do Pandar128: a mesma função por quadro da avaliação (scripts/lane_eval_pandar128.py:run_frame)
# ----------------------------------------------------------------------------------------------------------------

DADOS = WS / "data/public/pandar128"
PESOS = WS / "data/models/lanes/unet_r18_v1.pt"
FINAL = WS / "results/lanes/estudo1_final"
RESUMO = SAIDA / "resumo_analitico.json"
EXTENSAO = 8.0
_CACHE: dict = {}


def quadros(nomes):
    """Roda os três métodos nos quadros pedidos, com a extensão de 8 m, e confere TP/FP/FN por célula e o erro do
    centro a 10 m contra os frames.csv da avaliação final. Guarda também a probabilidade da rede."""
    import csv
    import torch
    sys.path.insert(0, str(WS / "scripts"))
    from lane_eval_pandar128 import run_frame
    from ot128.lanes.bev import PANDAR128_GRID as G
    from ot128.lanes.classic import CLASSICOS, candidate_mask
    from ot128.lanes.geometry import CorridorConfig, FitConfig
    from ot128.lanes.net import LaneUNet, load_predictor, make_input
    from ot128.lanes.pandar128 import iter_local_frames, load_frame, load_polylines

    falta = [n for n in nomes if n not in _CACHE]
    if not falta:
        return [_CACHE[n] for n in nomes]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rede, _ = load_predictor(PESOS, device=dev)
    ck = torch.load(PESOS, weights_only=True, map_location="cpu")
    modelo = LaneUNet(pretrained=False)
    modelo.load_state_dict(ck["model"])
    modelo.to(dev).eval()
    pred = {"absoluto": lambda b: candidate_mask(b, G, CLASSICOS["absoluto"]),
            "razao": lambda b: candidate_mask(b, G, CLASSICOS["razao"]), "rede": rede}
    pastas = {"absoluto": "classico_absoluto_ext8m", "razao": "classico_razao_ext8m", "rede": "rede_ext8m"}
    todos = {(f.split, f.trace, f.k): f for f in iter_local_frames(DADOS, splits=("test", "validation"))}
    cenarios = json.loads(RESUMO.read_text())["cenarios"]
    for n in falta:
        split = "validation" if n == "validacao" else "test"
        trace, k = ("Veh01_20230208_105703_001", 20) if n == "validacao" else (
            cenarios[n]["trajeto"], cenarios[n]["quadro"])
        frame = todos[(split, trace, k)]
        bev, rotulo = load_frame(frame)
        polys = load_polylines(DADOS, split, trace)[k]
        res = {m: run_frame(bev, rotulo, polys, p, FitConfig(), CorridorConfig(extend_m=EXTENSAO))
               for m, p in pred.items()}
        with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            prob = torch.sigmoid(modelo(torch.from_numpy(make_input(bev))[None].to(dev)).float())[0, 0].cpu().numpy()
        conf = {}
        for m, r in res.items():
            if split != "test":
                conf[m] = "quadro ilustrativo da validação; calculado com run_frame e configuração final"
                continue
            with (FINAL / pastas[m] / "frames.csv").open() as f:
                linha = next(x for x in csv.DictReader(f) if x["trace"] == trace and int(x["k"]) == k)
            salvo = (int(linha["cell_tp"]), int(linha["cell_fp"]), int(linha["cell_fn"]), linha["center_err_10m"])
            agora = (*map(int, r["cell"]), f"{r['cor'].center[1]:.3f}")
            if salvo != agora:
                raise AssertionError(f"{n}/{m}: {agora} difere da avaliação salva {salvo}")
            conf[m] = "TP/FP/FN e erro do centro a 10 m idênticos a " + str((FINAL / pastas[m]).relative_to(WS))
        import hashlib
        _CACHE[n] = dict(nome=n, trace=trace, k=k, split=split, bev=bev, rotulo=rotulo > 0,
                         polys=polys, res=res, prob=prob, conferencia=conf, grade=G,
                         fontes_sha256={str(p.relative_to(WS)): hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in (frame.input_path, frame.target_path, PESOS)})
    return [_CACHE[n] for n in nomes]


def pontos_celulas(g, sel):
    """(y, x) em metros das células selecionadas (matriz com as bordas de preenchimento)."""
    r, c = np.nonzero(sel)
    x, y = g.to_metric(r, c)
    return y, x


def mapa(ax, lat, frente):
    """Eixos de um mapa visto de cima: frente para cima, esquerda à esquerda, 1 m = 1 m."""
    ax.set_xlim(lat, -lat)
    ax.set_ylim(*frente)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.tick_params(axis="both", length=2.5, color=EIXO, labelsize=8.5)
    ax.xaxis.set_major_locator(FixedLocator([5, 0, -5]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
    ax.plot([0], [frente[0] + 0.9], marker="^", ms=5, color=TINTA, zorder=6)   # o veículo, olhando para cima


def contraste(v):
    """Contraste do quadro: até a mediana dos retornos (o asfalto típico) fica cinza-claro; acima, escurece até o
    percentil 99,5. É só para ver; os métodos recebem os valores originais."""
    a, b = np.median(v), np.percentile(v, 99.5)
    t = np.clip((v - a) / max(b - a, 1e-6), 0, 1) ** 0.8
    return 0.86 - 0.86 * t


def entrada(ax, g, bev, s=0.8):
    y, x = pontos_celulas(g, bev > 0)
    v = bev[bev > 0]
    ordem = np.argsort(v)                          # os mais refletivos por cima
    cinza = contraste(v)[ordem]
    ax.scatter(y[ordem], x[ordem], s=s, c=np.repeat(cinza[:, None], 3, axis=1), linewidths=0, rasterized=True)


def celulas(ax, g, bev, mascara, rotulo, s=1.7):
    """Contexto bem claro (todas as células com retorno) e, por cima, perdidas, acertos e falsos positivos."""
    y, x = pontos_celulas(g, bev > 0)
    ax.scatter(y, x, s=0.5, c="#e8e7e2", linewidths=0, rasterized=True)
    for sel, cor in ((~mascara & rotulo, PERDIDA), (mascara & rotulo, ACERTO), (mascara & ~rotulo, FALSO)):
        y, x = pontos_celulas(g, sel)
        ax.scatter(y, x, s=s, c=cor, linewidths=0, rasterized=True)


def corredor(ax, cor, x10=10.0):
    """Limites do corredor: trecho observado contínuo, extensão tracejada; centro a 10 m como ponto."""
    for linha in (cor.left, cor.right):
        if linha is None:
            continue
        x = np.linspace(linha.x_min, linha.x_max, 200)
        ax.plot(linha.y_at(x), x, color=TINTA, lw=0.7, zorder=4)
        for a0, a1 in ((linha.x_min - cor.extend_m, linha.x_min), (linha.x_max, linha.x_max + cor.extend_m)):
            x = np.linspace(max(a0, 0), min(a1, 40), 60)
            if x[-1] > x[0]:
                ax.plot(linha.y_at(x), x, color=TINTA, lw=0.7, ls=(0, (2.2, 1.6)), zorder=4)
    c = float(cor.center_at(x10))
    if np.isfinite(c):
        ax.plot([c], [x10], marker="o", ms=4.6, mfc="white", mec=TINTA, mew=0.9, zorder=5)


def contagens(ax, tp, fp, fn):
    """Uma linha logo acima do mapa: quadradinho da cor e a contagem de células (acerto, falso positivo, perdida)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
    partes = []
    for cor, v in ((ACERTO, tp), (FALSO, fp), (PERDIDA, fn)):
        q = DrawingArea(6, 6)
        q.add_artist(plt.Rectangle((0, 0), 6, 6, color=cor))
        partes += [q, TextArea(f"{v:,}".replace(",", "."), textprops=dict(fontsize=8.5, color=TINTA))]
    caixa = HPacker(children=partes, align="center", pad=0, sep=3)
    ax.add_artist(AnchoredOffsetbox(loc="lower left", child=caixa, bbox_to_anchor=(0, 1.005),
                                    bbox_transform=ax.transAxes, frameon=False, borderpad=0, pad=0))


def legenda_celulas(fig, y=0.0, com_corredor=True):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    cel = [Patch(color=ACERTO, label="acerto"), Patch(color=FALSO, label="falso positivo"),
           Patch(color=PERDIDA, label="pintura perdida")]
    cor = [Line2D([], [], color=TINTA, lw=0.7, label="linha da faixa do carro"),
           Line2D([], [], color=TINTA, lw=0.7, ls=(0, (2.2, 1.6)), label="prolongamento (até 8 m)"),
           Line2D([], [], color=TINTA, marker="o", ms=4.6, mfc="white", mew=0.9, lw=0, label="centro a 10 m")]
    itens = [h for par in zip(cel, cor) for h in par] if com_corredor else cel    # duas linhas: células, corredor
    fig.legend(handles=itens, loc="lower center", bbox_to_anchor=(0.5, y), ncol=3, fontsize=8.5,
               handlelength=1.6, handleheight=0.8, columnspacing=1.6, handletextpad=0.5, labelspacing=0.4)


def fig_quadros(lat=6.5, frente=(0.0, 22.0)):
    """Quadros típicos dos três trajetos destacados numa só figura: colunas = cenário (seco, chuva, urbano),
    linhas = variante absoluta e rede. Recorte de 0 a 22 m à frente e ±6,5 m na lateral, para as marcas crescerem."""
    cenarios = (("seco", "Sem chuva"), ("chuva", "Com chuva"), ("urbano", "Área urbana"))
    metodos = (("absoluto", "Variante absoluta"), ("rede", "Rede"))
    qs = quadros([c for c, _ in cenarios])
    esq, dir, sup, inf, vao, vao_v = 0.66, 0.04, 0.44, 0.95, 0.10, 0.30
    lm = (LARGURA - esq - dir - 2 * vao) / 3
    hm = lm * (frente[1] - frente[0]) / (2 * lat)
    altura = 2 * hm + vao_v + sup + inf
    fig, axs = plt.subplots(2, 3, figsize=(LARGURA, altura), sharey=True, sharex=True)
    margens(fig, esq=esq, dir=dir, inf=inf, sup=sup, wspace=vao / lm, hspace=vao_v / hm)
    selecao = json.loads(RESUMO.read_text())["cenarios"]
    dados = {"extensao_m": EXTENSAO, "recorte_m": {"frente": list(frente), "lateral": lat}}
    for col, (q, (cen, titulo)) in enumerate(zip(qs, cenarios)):
        g, bev, rot = q["grade"], q["bev"], q["rotulo"]
        dados[cen] = {"trajeto": q["trace"], "quadro": q["k"], "selecao": selecao[cen],
                      "conferencia": q["conferencia"], "fontes_sha256": q["fontes_sha256"],
                      "pintura_anotada": int(rot.sum())}
        for lin, (m, _) in enumerate(metodos):
            ax, r = axs[lin, col], q["res"][m]
            mapa(ax, lat, frente)
            celulas(ax, g, bev, r["mask"], rot)
            corredor(ax, r["pred_cor"])
            ax.axhline(10, color=APAGADA, lw=0.5, ls=(0, (4, 2)), zorder=2)
            contagens(ax, *map(int, r["cell"]))
            lim = {lado: (None if l is None else [round(float(l.x_min), 2), round(float(l.x_max), 2)])
                   for lado, l in (("esquerdo", r["pred_cor"].left), ("direito", r["pred_cor"].right))}
            dados[cen][m] = {"tp_fp_fn": list(map(int, r["cell"])), "corredor": r["pred_cor"].status,
                             "erro_centro_10m": float(r["cor"].center[1]), "limites_observados_x_m": lim}
        axs[0, col].set_title(titulo, pad=15, y=1.0)
    for lin, (_, nome) in enumerate(metodos):
        axs[lin, 0].set_ylabel("$x$, à frente (m)")
        caixa = axs[lin, 0].get_position()
        fig.text(0.16 / LARGURA, (caixa.y0 + caixa.y1) / 2, nome, rotation=90, ha="center", va="center",
                 fontsize=10)
    for ax in axs[0]:
        ax.tick_params(labelbottom=False)
    fig.text(0.5 * (esq + LARGURA - dir) / LARGURA, 0.50 / altura, "$y$, lateral (m), positivo à esquerda",
             ha="center", va="center", fontsize=10)
    legenda_celulas(fig)
    salvar(fig, "comparacao_quadros", dados)


def fig_passos(nome="validacao", lat=6.0, frente=(4.0, 24.0), com_contagens=False):
    """Etapas da variante absoluta e da rede num quadro seco: o que cada critério deixa passar."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from ot128.lanes.classic import CLASSICOS, band_thresholds, local_background
    (q,) = quadros([nome])
    g, bev, rot = q["grade"], q["bev"], q["rotulo"]
    cfg = CLASSICOS["absoluto"]
    ret = bev > 0
    thr = band_thresholds(bev, g, cfg)
    acima = ret & (bev >= np.where(np.isnan(thr), np.inf, thr)[None, :])
    fundo = local_background(bev, g, cfg)
    final = acima & (bev - fundo >= cfg.c_min) & (bev >= cfg.ratio_min * fundo)
    r_abs, r_rede = q["res"]["absoluto"], q["res"]["rede"]
    if not np.array_equal(final, r_abs["mask"]):
        raise AssertionError("etapas da variante absoluta não reproduzem a máscara avaliada")

    esq, dir, sup, inf, vao, vao_v = 0.42, 0.04, 0.42, 0.95, 0.10, 0.50
    lm = (LARGURA - esq - dir - 2 * vao) / 3
    hm = lm * (frente[1] - frente[0]) / (2 * lat)
    altura = 2 * hm + vao_v + sup + inf
    fig, axs = plt.subplots(2, 3, figsize=(LARGURA, altura), sharey=True, sharex=True)
    margens(fig, esq=esq, dir=dir, inf=inf, sup=sup, wspace=vao / lm, hspace=vao_v / hm)
    for ax in axs.flat:
        mapa(ax, lat, frente)
        ax.lines[-1].remove()                      # sem o marcador do veículo: o recorte começa a 4 m
    for ax in axs[0]:
        ax.tick_params(labelbottom=False)
    for ax in axs[:, 0]:
        ax.set_ylabel("$x$, à frente (m)")

    a, b, c = axs[0]
    entrada(a, g, bev)
    for poly in q["polys"]:
        a.plot(poly[:, 1], poly[:, 0], color=TINTA2, lw=0.65, ls=(0, (3, 2)), zorder=5)
    a.set_title("(a) Entrada", pad=15, y=1.0)
    celulas(b, g, bev, acima, rot)
    b.set_title("(b) Limiar por distância", pad=15, y=1.0)
    if com_contagens:
        contagens(b, *(int(v) for v in ((acima & rot).sum(), (acima & ~rot).sum(), (~acima & rot).sum())))
    celulas(c, g, bev, final, rot)
    c.set_title("(c) Fundo local", pad=15, y=1.0)
    if com_contagens:
        contagens(c, *map(int, r_abs["cell"]))

    d, e, f = axs[1]
    azul = LinearSegmentedColormap.from_list("azul", ["#e3edfa", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
    y, x = pontos_celulas(g, ret)
    pr = q["prob"][ret]
    ordem = np.argsort(pr)
    sc = d.scatter(y[ordem], x[ordem], s=0.8, c=pr[ordem], cmap=azul, vmin=0, vmax=1, linewidths=0, rasterized=True)
    d.set_title("(d) Probabilidade", pad=15, y=1.0)
    cax = d.inset_axes([0.075, 1.012, 0.5, 0.026])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[])
    cb.outline.set_visible(False)
    for xt, t in ((0.0, "0"), (0.6, "1")):
        d.text(xt, 1.025, t, transform=d.transAxes, fontsize=8.5, va="center", color=TINTA)
    celulas(e, g, bev, r_rede["mask"], rot)
    e.set_title("(e) Máscara da rede", pad=15, y=1.0)
    if com_contagens:
        contagens(e, *map(int, r_rede["cell"]))
    y, x = pontos_celulas(g, ret)
    f.scatter(y, x, s=0.5, c="#e8e7e2", linewidths=0, rasterized=True)
    for linha in r_rede["lines"]:
        xx = np.linspace(linha.x_min, linha.x_max, 200)
        f.plot(linha.y_at(xx), xx, color=REDE, lw=1.1, zorder=3)
    corredor(f, r_rede["pred_cor"])
    f.set_title("(f) Linhas da faixa do carro", pad=15, y=1.0)

    fig.text(0.5 * (esq + LARGURA - dir) / LARGURA, 0.47 / altura, "$y$, lateral (m), positivo à esquerda",
             ha="center", va="center", fontsize=10)
    from matplotlib.patches import Patch
    itens = [Patch(color=ACERTO, label="acerto"), Patch(color=FALSO, label="falso positivo"),
             Patch(color=PERDIDA, label="pintura perdida"), Line2D([], [], color=REDE, lw=1.1, label="linha ajustada"),
             Line2D([], [], color=TINTA, lw=0.7, label="linha da faixa do carro"),
             Line2D([], [], color=TINTA, lw=0.7, ls=(0, (2.2, 1.6)), label="prolongamento"),
             Line2D([], [], color=TINTA, marker="o", ms=4.6, mfc="white", mew=0.9, lw=0, label="centro a 10 m")]
    fig.legend(handles=itens, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8.5, handlelength=1.4,
               handleheight=0.8, columnspacing=1.0, handletextpad=0.4)
    salvar(fig, "passos_metodos", {
        "trajeto": q["trace"], "quadro": q["k"], "conjunto": q["split"],
        "fontes_sha256": q["fontes_sha256"], "variante": "absoluto", "parametros": {
            "k_mad": cfg.k_mad, "t_min": cfg.t_min, "c_min": cfg.c_min, "faixa_m": cfg.band_m, "janela_m": cfg.local_m},
        "limiar_por_distancia": {"acertos": int((acima & rot).sum()), "falsos": int((acima & ~rot).sum()),
                                 "perdidas": int((~acima & rot).sum())},
        "final_absoluto": list(map(int, r_abs["cell"])), "final_rede": list(map(int, r_rede["cell"])),
        "linhas_rede": len(r_rede["lines"]), "corredor_rede": r_rede["pred_cor"].status,
        "conferencia": q["conferencia"]})


# ----------------------------------------------------------------------------------------------------------------
# OT128 em bancada: da nuvem à vista de cima (mesma points_to_bev da preparação dos dados)
# ----------------------------------------------------------------------------------------------------------------

CAPTURA = Path("/mnt/c/ot128/sessions/20261014_182117Z_pessoas_andando/ot128/ot128.pcap")
RESUMO_BANCADA = WS / "results/lanes/bancada_teste_seco_pessoas/resumo.json"
_BANCADA: dict = {}


def bancada():
    if _BANCADA:
        return _BANCADA
    from scripts.lane_bench import load_revolutions
    from ot128.lanes.bev import PANDAR128_GRID as G, RoadFrame, points_to_bev
    meta = json.loads(RESUMO_BANCADA.read_text())
    xyz, refl, voltas = load_revolutions(CAPTURA, 1)
    quadro = RoadFrame.from_ground(np.array(meta["floor_normal_sensor"]), meta["sensor_height_m"],
                                   meta.get("forward_azimuth_deg", 0.0))
    p = quadro.apply(xyz)
    bev, cont = points_to_bev(xyz, refl, quadro, G)
    lin, col, dentro = G.cell_of(p[:, 0], p[:, 1])
    assert int(cont.sum()) == int(dentro.sum())
    # célula didática: 3 a 7 retornos junto ao piso, entre 1 e 5 m à frente (mesmo critério de lane_visual_bev.py)
    plano = lin * G.shape[1] + col
    ids_val = np.flatnonzero(dentro)
    ordem = ids_val[np.argsort(plano[ids_val], kind="stable")]
    chaves, ini, tam = np.unique(plano[ordem], return_index=True, return_counts=True)
    escolhas = []
    for ch, i0, n in zip(chaves, ini, tam):
        if not 3 <= n <= 7:
            continue
        ids = ordem[i0:i0 + n]
        r, c = divmod(int(ch), G.shape[1])
        x, y = G.to_metric(r, c)
        b = refl[ids]
        if 1 < x < 5 and abs(y) < 3 and np.max(np.abs(p[ids, 2])) < 0.1 and b.min() > 0:
            escolhas.append((int(b.max()) - int(b.min()), r, c, ids))
    _, er, ec, ids = max(escolhas, key=lambda e: e[0])
    assert bev[er, ec] == np.float32(np.float16(float(refl[ids].min()) / 255.0))
    _BANCADA.update(G=G, xyz=xyz, refl=refl, p=p, bev=bev, cont=cont, voltas=voltas, cel=(er, ec), ids=ids,
                    meta=meta)
    return _BANCADA


# ----------------------------------------------------------------------------------------------------------------
# Refletividade da pintura e do fundo, por trajeto (todos os quadros baixados dos 29 trajetos)
# ----------------------------------------------------------------------------------------------------------------

SESSAO_CHUVA = "Veh01_20231019_114352"      # 5 trajetos; o artigo do conjunto conta 5 trajetos com chuva entre 29
PISO_ABSOLUTO = 0.45                         # t_min da variante absoluta (ot128/lanes/classic.py)


def _quantil_hist(h, q):
    c = np.cumsum(h)
    return int(np.searchsorted(c, q * c[-1])) / 255.0


def estatisticas_refletividade():
    """Histogramas por byte (refletividade × 255) das células com retorno: pintura anotada e fundo, por trajeto."""
    arq = SAIDA / "refletividade_por_trajeto.json"
    if arq.exists():
        return json.loads(arq.read_text())
    from ot128.lanes.pandar128 import iter_local_frames, load_frame
    hist: dict = {}
    for fr in iter_local_frames(DADOS):
        bev, rot = load_frame(fr)
        ret = bev > 0
        b = np.clip(np.rint(bev[ret].astype(np.float32) * 255), 0, 255).astype(np.int64)
        pint = rot[ret] > 0
        h = hist.setdefault(fr.trace, {"conjunto": fr.split, "quadros": 0, "pintura": np.zeros(256, np.int64),
                                       "fundo": np.zeros(256, np.int64)})
        h["pintura"] += np.bincount(b[pint], minlength=256)
        h["fundo"] += np.bincount(b[~pint], minlength=256)
        h["quadros"] += 1
    piso = int(np.ceil(PISO_ABSOLUTO * 255 - 1e-9))          # menor byte com float16(byte/255) >= 0,45
    trajetos = {}
    for t, h in sorted(hist.items()):
        trajetos[t] = {
            "conjunto": h["conjunto"], "chuva": t.startswith(SESSAO_CHUVA), "quadros": h["quadros"],
            "celulas_pintura": int(h["pintura"].sum()), "celulas_fundo": int(h["fundo"].sum()),
            "pintura_mediana": _quantil_hist(h["pintura"], 0.5), "fundo_mediana": _quantil_hist(h["fundo"], 0.5),
            "fundo_p90": _quantil_hist(h["fundo"], 0.9),
            "pintura_frac_acima_piso": float(h["pintura"][piso:].sum() / max(h["pintura"].sum(), 1)),
            "hist_pintura": h["pintura"].tolist(), "hist_fundo": h["fundo"].tolist()}
    dados = {"fonte": str(DADOS.relative_to(WS)), "quadros": "todos os baixados (treino 1/5, validação e teste 1/20)",
             "unidade": "byte = refletividade × 255 (entrada do Pandar128 = float16(byte/255))",
             "piso_absoluto": PISO_ABSOLUTO, "byte_piso": piso, "trajetos": trajetos}
    SAIDA.mkdir(parents=True, exist_ok=True)
    arq.write_text(json.dumps(dados, ensure_ascii=False) + "\n", encoding="utf-8")
    return dados


def fig_refletividade():
    d = estatisticas_refletividade()
    tr = d["trajetos"]
    grupos = (("sem_chuva", "Sem chuva", [t for t in tr if not tr[t]["chuva"]]),
              ("com_chuva", "Com chuva", [t for t in tr if tr[t]["chuva"]]))
    passo = 5                                           # bytes por classe do histograma (~0,02 de refletividade)
    fig, axs = plt.subplots(1, 2, figsize=(LARGURA, 2.45), sharex=True)
    margens(fig, esq=0.45, dir=0.14, inf=0.42, sup=0.26, wspace=0.30)
    resumo = {}
    for ax, (chave_grupo, nome, ts) in zip(axs, grupos):
        for chave, cor, rot in (("hist_fundo", APAGADA, "fundo"), ("hist_pintura", TINTA, "pintura")):
            h = np.sum([tr[t][chave] for t in ts], axis=0)
            inicios = np.arange(0, 255, passo)
            h = np.add.reduceat(h, inicios)
            frac = 100 * h / h.sum()
            borda = np.append(inicios, 255) / 255  # último intervalo fechado inclui o byte 255
            ax.stairs(frac, borda, color=cor, lw=1.2, fill=False, zorder=3)
            ax.stairs(frac, borda, color=cor, alpha=0.10, fill=True, lw=0, zorder=2)
            topo = int(np.argmax(frac[:-1]))             # rótulo fora da classe final
            ax.annotate(rot, ((borda[topo] + borda[topo + 1]) / 2, frac[topo]), xytext=(4, 2),
                        textcoords="offset points", fontsize=9, color=TINTA2)
        ax.axvline(PISO_ABSOLUTO, color=ABSOLUTO, lw=1.0, zorder=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        eixo_decimal(ax, "x", 1)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
        ax.set_xlabel("Refletividade")
        n = len(ts)
        ax.set_title(f"{nome} ({n} trajetos)")
        resumo[chave_grupo] = {"trajetos": ts,
                        "pintura_mediana": [min(tr[t]["pintura_mediana"] for t in ts), max(tr[t]["pintura_mediana"] for t in ts)],
                        "fundo_mediana": [min(tr[t]["fundo_mediana"] for t in ts), max(tr[t]["fundo_mediana"] for t in ts)],
                        "fundo_p90": [min(tr[t]["fundo_p90"] for t in ts), max(tr[t]["fundo_p90"] for t in ts)],
                        "pintura_frac_acima_piso": [min(tr[t]["pintura_frac_acima_piso"] for t in ts),
                                                    max(tr[t]["pintura_frac_acima_piso"] for t in ts)]}
    axs[0].set_ylabel("Células (\\%)")
    for ax in axs:
        ax.annotate("piso da variante\nabsoluta", (PISO_ABSOLUTO, ax.get_ylim()[1] * 0.97), xytext=(4, 0),
                    textcoords="offset points", fontsize=9, color=TINTA2, va="top", ha="left",
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"), zorder=6)
    salvar(fig, "refletividade_chuva", {"origem": "results/figuras_tcc/refletividade_por_trajeto.json",
                                        "classe_bytes": passo, "ultimo_intervalo_bytes": [250,255],
                                        "piso_absoluto": PISO_ABSOLUTO, "grupos": resumo})


def fig_tempos(limite=100.0, x_max=130.0):
    """Tempo por quadro (máscara + etapa geométrica) dos três métodos no teste, com o intervalo de 100 ms."""
    import csv
    metodos = (("rede", "Rede", REDE), ("classico_razao", "Variante por razão", RAZAO),
               ("classico_absoluto", "Variante absoluta", ABSOLUTO))
    fig, ax = plt.subplots(figsize=(LARGURA, 2.1))
    margens(fig, esq=1.30, dir=0.10, inf=0.42, sup=0.24)
    rng = np.random.default_rng(0)
    dados = {}
    for i, (pasta, rot, cor) in enumerate(metodos):
        with (FINAL / pasta / "frames.csv").open() as f:
            t = np.array([float(r["t_mask_ms"]) + float(r["t_fit_ms"]) for r in csv.DictReader(f)])
        y = i + rng.uniform(-0.22, 0.22, t.size)
        dentro = t <= x_max
        ax.scatter(t[dentro], y[dentro], s=5, color=cor, alpha=0.55, linewidths=0, zorder=3, rasterized=True)
        p50, p95 = np.percentile(t, [50, 95])
        for v, alt in ((p50, 0.34), (p95, 0.26)):
            ax.plot([v, v], [i - alt, i + alt], color=TINTA, lw=1.1 if v == p50 else 0.7, zorder=4)
        fora = t[~dentro]
        if fora.size:
            ax.annotate(f"{fora.size} quadro: {num(fora.max(), 0)} ms" if fora.size == 1 else
                        f"{fora.size} quadros, até {num(fora.max(), 0)} ms", (x_max, i), xytext=(-8, 0),
                        textcoords="offset points", va="center", ha="right", fontsize=8.5, color=TINTA2)
            ax.plot([x_max - 0.8], [i], marker=">", ms=4.5, color=cor, clip_on=False, zorder=4)
        dados[pasta] = {"quadros": int(t.size), "mediana_ms": float(p50), "p95_ms": float(p95),
                        "maximo_ms": float(t.max()), "acima_do_limite": int((t > limite).sum())}
    ax.axvline(limite, color=TINTA2, lw=0.8, zorder=2)
    ax.text(limite, 2.62, f"{num(limite, 0)} ms (10 Hz)", ha="center", va="bottom", fontsize=8.5, color=TINTA2)
    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.5, 2.55)
    ax.set_yticks(range(3), [m[1] for m in metodos])
    ax.tick_params(axis="y", labelsize=9, labelcolor=TINTA, length=0)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
    ax.grid(axis="x", color=GRADE, lw=0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Tempo por quadro, máscara e etapa geométrica (ms)")
    salvar(fig, "tempos_quadro", {"origem": "results/lanes/estudo1_final/*/frames.csv (t_mask_ms + t_fit_ms)",
                                  "marcas": "traço maior = mediana; traço menor = percentil 95", "metodos": dados})


def fig_nuvem_celula_bev():
    """Da nuvem do OT128 à vista de cima, em duas linhas: (a) vista lateral alinhada ao chão e (b) vista de cima em
    cinza linear; (c) retornos de uma célula de 4 cm e (d) valores guardados na vizinhança (menor byte / 255)."""
    from matplotlib.colors import LinearSegmentedColormap
    b = bancada()
    G, p, refl, bev, cont = b["G"], b["p"], b["refl"], b["bev"], b["cont"]
    er, ec = b["cel"]
    ids = b["ids"]
    cx, cy = (float(v) for v in G.to_metric(er, ec))
    altura_sensor = float(b["meta"]["sensor_height_m"])
    alt_fig = 4.65
    fig = plt.figure(figsize=(LARGURA, alt_fig))

    def caixa(esq, base, larg, alt):                    # posição em polegadas
        return fig.add_axes([esq / LARGURA, base / alt_fig, larg / LARGURA, alt / alt_fig])

    a = caixa(0.45, 2.80, 3.55, 1.36)
    lado = (p[:, 0] > -0.3) & (p[:, 0] < 6.5) & (np.abs(p[:, 1]) < 3.0) & (p[:, 2] > -0.3) & (p[:, 2] < 2.3)
    v = refl[lado].astype(float)
    ordem = np.argsort(v)
    a.scatter(p[lado, 0][ordem], p[lado, 2][ordem], s=0.35, linewidths=0, rasterized=True,
              c=np.repeat(contraste(v)[ordem][:, None], 3, axis=1))
    a.axhline(0, color=REDE, lw=0.7, zorder=3)
    a.text(6.45, 0.05, "chão, $z = 0$", ha="right", va="bottom", fontsize=8.5, color=TINTA2)
    a.plot([0], [altura_sensor], marker="s", ms=4.5, color=TINTA, zorder=5)
    a.annotate(f"sensor, a {num(altura_sensor, 2)} m", (0, altura_sensor), xytext=(-2, 9), textcoords="offset points",
               fontsize=8.5, color=TINTA2, ha="left", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    a.set_xlim(-0.3, 6.5)
    a.set_ylim(-0.3, 2.3)
    a.set_aspect("equal")
    a.grid(False)
    a.xaxis.set_major_locator(MultipleLocator(1))
    a.yaxis.set_major_locator(MultipleLocator(1))
    for eixo in (a.xaxis, a.yaxis):
        eixo.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
    a.tick_params(length=2.5, labelsize=8.5, color=EIXO)
    a.set_xlabel("$x$, à frente (m)")
    a.set_ylabel("$z$ (m)")
    a.set_title("(a) Vista lateral, depois do alinhamento ao chão", pad=6)

    c = caixa(4.18, 2.70, 1.45, 1.45)
    (pt, _), (pl, _) = G.pad
    h, w = G.core_shape
    nuc = bev[pt:pt + h, pl:pl + w].T[::-1, :]               # frente para cima, esquerda à esquerda
    janela = nuc[int((G.x_max - 6.0) / G.cell):, int((G.y_max - 3.0) / G.cell):int((G.y_max + 3.0) / G.cell)]
    topo = float(np.ceil(np.percentile(janela[janela > 0], 99) / 0.05) * 0.05)
    cinza = LinearSegmentedColormap.from_list("cinza", ["#dcdcdc", "#000000"])
    cinza.set_bad("white")
    im = c.imshow(np.ma.masked_where(nuc <= 0, nuc), extent=(G.y_max, G.y_min, G.x_min, G.x_max), origin="upper",
                  cmap=cinza, vmin=0, vmax=topo, interpolation="nearest")
    mapa(c, 3.0, (0.0, 6.0))
    c.lines[-1].remove()
    c.plot([0], [0.12], marker="^", ms=5, color=TINTA, zorder=6)
    c.xaxis.set_major_locator(FixedLocator([2, 0, -2]))
    c.yaxis.set_major_locator(MultipleLocator(2))
    c.set_xlabel("$y$ (m)")
    c.set_ylabel("$x$ (m)")
    c.add_patch(plt.Rectangle((cy - 0.25, cx - 0.25), 0.5, 0.5, fill=False, ec=REDE, lw=0.9, zorder=5))
    c.set_title("(b) Vista superior", pad=6)
    cb = fig.colorbar(im, cax=caixa(5.72, 2.70, 0.07, 1.45), ticks=[0, topo / 2, topo])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 2)))
    cb.ax.tick_params(labelsize=8, length=2, color=EIXO)
    cb.outline.set_visible(False)

    meia = 1.5 * G.cell
    d = caixa(0.45, 0.32, 1.62, 1.62)
    for k in range(4):
        d.axvline(cy - meia + k * G.cell, color=GRADE, lw=0.7, zorder=1)
        d.axhline(cx - meia + k * G.cell, color=GRADE, lw=0.7, zorder=1)
    perto = (np.abs(p[:, 0] - cx) <= meia) & (np.abs(p[:, 1] - cy) <= meia)
    perto[ids] = False
    d.scatter(p[perto, 1], p[perto, 0], s=10, c=APAGADA, linewidths=0, zorder=3)
    d.scatter(p[ids, 1], p[ids, 0], s=18, c=TINTA, linewidths=0.6, edgecolors="white", zorder=4)
    for i in ids:
        dx = 5 if p[i, 1] < cy else -5
        iguais = sorted((j for j in ids if refl[j] == refl[i]), key=lambda j: p[j, 0])
        dy = np.linspace(-6, 6, len(iguais))[iguais.index(i)] if len(iguais) > 1 else 2
        d.annotate(f"{int(refl[i])}", (p[i, 1], p[i, 0]), xytext=(dx, dy), textcoords="offset points", fontsize=8.5,
                   ha="left" if dx > 0 else "right", color=TINTA, zorder=5,
                   bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.9))
    d.add_patch(plt.Rectangle((cy - G.cell / 2, cx - G.cell / 2), G.cell, G.cell, fill=False, ec=REDE, lw=1.2,
                              zorder=5))
    d.set_xlim(cy + meia, cy - meia)
    d.set_ylim(cx - meia, cx + meia)
    d.set_aspect("equal")
    d.set_xticks([])
    d.set_yticks([])
    d.grid(False)
    for borda in d.spines.values():
        borda.set_visible(False)
    d.annotate("", (cy + G.cell / 2, cx - meia - 0.003), (cy - G.cell / 2, cx - meia - 0.003),
               arrowprops=dict(arrowstyle="<->", lw=0.6, color=TINTA2, shrinkA=0, shrinkB=0), annotation_clip=False)
    d.text(cy, cx - meia - 0.006, "4 cm", ha="center", va="top", fontsize=8.5, color=TINTA2)
    d.set_title("(c) Retornos de uma célula (byte)", pad=6)

    bytes_cel = sorted(int(v) for v in refl[ids])
    valor = float(bev[er, ec])
    meio = (0.45 + 1.62 + 4.18) / 2 / LARGURA
    fig.text(meio, 1.42 / alt_fig, f"{len(ids)} retornos na célula", ha="center", fontsize=9, color=TINTA2)
    fig.text(meio, 1.20 / alt_fig, f"menor byte: {min(bytes_cel)}", ha="center", fontsize=9, color=TINTA2)
    fig.text(meio, 0.72 / alt_fig, f"{min(bytes_cel)} / 255 = {num(valor, 3)}", ha="center", fontsize=10, color=TINTA)
    fig.patches.append(matplotlib.patches.FancyArrowPatch(((0.45 + 1.62 + 0.25) / LARGURA, 1.02 / alt_fig),
                                                          ((4.18 - 0.25) / LARGURA, 1.02 / alt_fig),
                                                          transform=fig.transFigure, arrowstyle="-|>",
                                                          mutation_scale=9, lw=0.8, color=TINTA2))

    e = caixa(4.18, 0.32, 1.62, 1.62)
    vals = np.zeros((3, 3))
    for i in range(3):              # linha da figura: x de cima para baixo; coluna: y da esquerda para a direita
        for j in range(3):          # na matriz, as linhas crescem com -y e as colunas com +x
            vals[i, j] = bev[er - 1 + j, ec + 1 - i]
    maior = max(vals.max(), 1e-6)
    for i in range(3):
        for j in range(3):
            v = vals[i, j]
            tom = 0.88 - 0.62 * v / maior if v > 0 else 1.0
            e.add_patch(plt.Rectangle((j, 2 - i), 1, 1, fc=(tom,) * 3, ec=GRADE if v == 0 else "white", lw=1.0))
            e.text(j + 0.5, 2 - i + 0.5, num(v, 3) if v > 0 else "0", ha="center", va="center", fontsize=9,
                   color="white" if tom < 0.5 else TINTA)
    e.add_patch(plt.Rectangle((1, 1), 1, 1, fill=False, ec=REDE, lw=1.6, zorder=5))
    e.set_xlim(-0.02, 3.02)
    e.set_ylim(-0.02, 3.02)
    e.set_aspect("equal")
    e.set_xticks([])
    e.set_yticks([])
    e.grid(False)
    for borda in e.spines.values():
        borda.set_visible(False)
    e.set_title("(d) Valores na imagem", pad=6)
    salvar(fig, "nuvem_celula_bev", {
        "captura": str(CAPTURA), "voltas": b["voltas"], "retornos": int(len(p)), "altura_sensor_m": altura_sensor,
        "retornos_na_vista_lateral": int(lado.sum()), "celula_matriz": [int(er), int(ec)], "centro_xy_m": [cx, cy],
        "bytes": bytes_cel, "retornos_na_celula": int(cont[er, ec]), "valor": valor, "vizinhanca_3x3": vals.tolist(),
        "escala_vista_de_cima": {"tipo": "cinza linear, de cinza-claro (0) a preto", "maximo": topo,
                                 "maximo_regra": "percentil 99 das células com retorno na janela, arredondado a 0,05",
                                 "sem_retorno": "branco"},
        "quadro_bancada": str(RESUMO_BANCADA.relative_to(WS))})


def fig_diferencas():
    """Floresta das diferenças pareadas do teste (incerteza.json), nos dois esquemas de reamostragem."""
    from matplotlib.lines import Line2D
    origem = WS / "results/lanes/estudo1_reproducao/incerteza.json"
    dados = json.loads(origem.read_text())
    pares = (("rede_menos_classico_absoluto", "Rede $-$ absoluta"), ("rede_menos_classico_razao", "Rede $-$ razão"),
             ("classico_razao_menos_classico_absoluto", "Razão $-$ absoluta"))
    paineis = (("iam_f1", "IAM-F1", ""), ("sucesso_10m", "Duas linhas certas\nsem prolongamento", ""),
               ("sucesso_10m", "Duas linhas certas\ncom prolongamento", "_ext8m"))
    alt_fig = 2.7
    fig, axs = plt.subplots(1, 3, figsize=(LARGURA, alt_fig), sharey=True)
    margens(fig, esq=1.12, dir=0.10, inf=0.95, sup=0.46, wspace=0.32)
    for ax, (metrica, titulo, sufixo) in zip(axs, paineis):
        for i, (par, _) in enumerate(pares):
            if sufixo:
                esq_, dir_ = par.split("_menos_")
                par = f"{esq_}{sufixo}_menos_{dir_}{sufixo}"
            d = dados["diferencas"][par][metrica]
            for dy, chave, cor, marca in ((-0.13, "ic95_trajeto", TINTA, "o"), (0.13, "ic95_blocos", REDE, "s")):
                lo, hi = d[chave]
                ax.plot([lo, hi], [i + dy] * 2, color=cor, lw=1.2, solid_capstyle="butt", zorder=3)
                ax.plot([d["valor"]], [i + dy], marker=marca, ms=4.2, color=cor, mec="white", mew=0.6, zorder=4)
        ax.axvline(0, color=TINTA2, lw=0.7, zorder=2)
        ax.set_title(titulo)
        ax.set_ylim(2.5, -0.5)
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        eixo_decimal(ax, "x", 1)
        ax.grid(axis="x", color=GRADE, lw=0.5)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=TINTA)
    axs[0].set_yticks(range(3), [p[1] for p in pares])
    fig.text(0.5 * (1.12 + LARGURA - 0.10) / LARGURA, 0.50 / alt_fig, "Diferença pareada (proporção)",
             ha="center", va="center", fontsize=10)
    fig.legend(handles=[Line2D([], [], marker="o", color=TINTA, lw=1.2, ms=4.2, mec="white", label="por trajeto"),
                        Line2D([], [], marker="s", color=REDE, lw=1.2, ms=4.2, mec="white", label="por blocos")],
               ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=9, columnspacing=1.6)
    salvar(fig, "diferencas_pareadas", {"origem": str(origem.relative_to(WS)), "diferencas": dados["diferencas"],
                                        "n_boot": dados["n_boot"], "esquemas": dados["esquemas"]})


def fig_estacoes():
    """Sucesso conjunto do corredor em cada estação à frente, sem e com a extensão de 8 m."""
    metodos = (("classico_absoluto", "Absoluta", ABSOLUTO, "o"), ("classico_razao", "Razão", RAZAO, "s"),
               ("rede", "Rede", REDE, "^"))
    fig, axs = plt.subplots(1, 2, figsize=(LARGURA, 2.7), sharey=True)
    margens(fig, esq=0.52, dir=0.12, inf=0.86, sup=0.30, wspace=0.25)
    saida = {}
    for ax, sufixo, titulo in zip(axs, ("", "_ext8m"), ("Sem prolongamento", "Com prolongamento de 8 m")):
        for pasta, rotulo, cor, marca in metodos:
            origem = FINAL / (pasta + sufixo) / "summary.json"
            cor_ = json.loads(origem.read_text())["total"]["corridor"]
            xs = sorted(float(k[:-1]) for k in cor_)
            ys = [cor_[f"{x:g}m"]["center"]["sucesso_conjunto"] for x in xs]
            ax.plot(xs, ys, label=rotulo, color=cor, marker=marca, ms=4, mec="white", mew=0.6)
            saida[pasta + sufixo] = {k: v["center"] for k, v in cor_.items()}
        ax.set(xlabel="Distância à frente do sensor (m)", ylim=(0, 1.03))
        ax.set_title(titulo)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:g}\n({cor_[f'{x:g}m']['center']['gt_frames']})" for x in xs])
        eixo_decimal(ax, "y", 1)
        saida["quadros_anotados"] = {f"{x:g}m": cor_[f"{x:g}m"]["center"]["gt_frames"] for x in xs}
    axs[0].set_ylabel("Duas linhas certas")
    alcas, rotulos = axs[0].get_legend_handles_labels()
    fig.legend(alcas, rotulos, ncol=3, loc="lower center", fontsize=9)
    salvar(fig, "corredor_estacoes", {"origem": "results/lanes/estudo1_final/*/summary.json:total.corridor",
                                      "metodos": saida})


def fig_trajetos():
    """IAM-F1 por trajeto de teste (avaliação local) ao lado dos valores publicados do SimpleLidarLane, em painéis
    separados: a amostragem, o treino e a implementação da métrica diferem, então não é um ranking direto."""
    dados = json.loads(RESUMO.read_text())["por_trajeto"]
    publicado = [0.9136, 0.9093, 0.9263, 0.9093, 0.8384, 0.5945]   # artigo do Pandar128, Tabela 3 (fichas A9-A14)
    trajetos = list(dados)
    if [t[-3:] for t in trajetos] != ["008", "012", "016", "111", "021", "005"]:
        raise AssertionError(f"ordem dos trajetos mudou: {trajetos}")
    rotulos_x = ["seco 1", "seco 2", "seco 3", "seco 4", "chuva", "urbano"]   # 008, 012, 016, 111, 021, 005
    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 2.9), sharey=True)
    margens(fig, esq=0.52, dir=0.10, inf=0.85, sup=0.30, wspace=0.25)
    estilos = (("classico_absoluto", "Absoluta", ABSOLUTO, "o"), ("classico_razao", "Razão", RAZAO, "s"),
               ("rede", "Rede", REDE, "^"))
    for deslocamento, (metodo, rotulo, cor, marca) in zip((-0.18, 0.0, 0.18), estilos):
        a.plot(np.arange(6) + deslocamento, [dados[t]["iam_f1"][metodo] for t in trajetos], ls="none",
               marker=marca, ms=4.5, color=cor, mec="white", mew=0.6, label=rotulo)
    b.plot(range(6), publicado, ls="none", marker="o", ms=5, mfc="white", mec=TINTA, mew=0.9)
    for ax in (a, b):
        ax.set(ylim=(0, 1.02), xticks=range(6), xticklabels=rotulos_x)
        ax.set_xlabel("Trajeto de teste")
        eixo_decimal(ax, "y", 1)
    a.set_ylabel("IAM-F1")
    a.set_title("Avaliação deste trabalho")
    b.set_title("SimpleLidarLane, valores publicados")
    alcas, rotulos = a.get_legend_handles_labels()
    fig.legend(alcas, rotulos, ncol=3, loc="lower center", fontsize=9)
    salvar(fig, "iam_por_trajeto", {
        "origem": str(RESUMO.relative_to(WS)), "por_trajeto": dados,
        "publicado": {"url": "https://arxiv.org/html/2511.07084v1", "tabela": 3,
                      "iam_f1": dict(zip(trajetos, publicado)), "media_publicada": 0.8486},
        "limite": "painéis separados: amostragem, treino e implementação de IAM-F1 distintos; não é ranking direto"})


# ----------------------------------------------------------------------------------------------------------------
# Fundamentação (cap. 2): figuras didáticas
# ----------------------------------------------------------------------------------------------------------------

def fig_perfil(trace="Veh01_20230208_105703_001", k=20, banda=(6.0, 8.0)):
    """(a) Vista de cima de um quadro de validação, com uma banda de distância destacada; (b) refletividade das células
    dessa banda contra a posição lateral, com a mediana, o limiar robusto, o piso e o limiar final da variante absoluta.
    Estatísticas calculadas como em band_thresholds (todas as células com retorno da banda, de -15 a 15 m)."""
    import hashlib
    from ot128.lanes.bev import PANDAR128_GRID as G
    from ot128.lanes.classic import CLASSICOS, band_thresholds
    from ot128.lanes.pandar128 import iter_local_frames, load_frame
    fr = next(f for f in iter_local_frames(DADOS, splits=("validation",)) if f.trace == trace and f.k == k)
    bev, rot = load_frame(fr)
    rot = rot > 0
    cfg = CLASSICOS["absoluto"]
    cols, rows = bev.shape[1], bev.shape[0]
    x_cols, _ = G.to_metric(np.zeros(cols), np.arange(cols))
    _, y_rows = G.to_metric(np.arange(rows), np.zeros(rows))
    cs = (x_cols >= banda[0]) & (x_cols < banda[1])
    sub, lab = bev[:, cs], rot[:, cs]
    ret = sub > 0
    v = sub[ret]
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    robusto = med + cfg.k_mad * 1.4826 * mad
    limiar = max(cfg.t_min, robusto)
    thr = band_thresholds(bev, G, cfg)
    if not np.allclose(thr[cs], limiar):
        raise AssertionError("limiar da figura difere de band_thresholds")
    ys = np.repeat(y_rows[:, None], cs.sum(), axis=1)

    # r8 (28/11/2026): versão para leigos, com a pintura anotada em verde no mapa, a região acima do corte
    # sombreada, rótulos em palavras e uma legenda comum aos dois painéis.
    altura = 3.75
    fig = plt.figure(figsize=(LARGURA, altura))
    lm = 1.95                                         # largura do mapa (pol.)
    base, topo = 0.95, 0.32
    a = fig.add_axes([0.42 / LARGURA, base / altura, lm / LARGURA, (altura - base - topo) / altura])
    b = fig.add_axes([(0.42 + lm + 0.62) / LARGURA, base / altura, (LARGURA - 0.42 - lm - 0.62 - 0.12) / LARGURA,
                      (altura - base - topo) / altura])
    lat, frente = 15.0, (0.0, 30.0)
    mapa(a, lat, frente)
    a.xaxis.set_major_locator(FixedLocator([10, 0, -10]))
    entrada(a, G, bev, s=0.35)
    yp, xp = pontos_celulas(G, rot)
    a.scatter(yp, xp, s=0.9, c=ACERTO, linewidths=0, rasterized=True, zorder=4)
    a.axhspan(*banda, color=ABSOLUTO, alpha=0.22, lw=0, zorder=1)
    a.axhline(banda[0], color=ABSOLUTO, lw=0.7, zorder=2)
    a.axhline(banda[1], color=ABSOLUTO, lw=0.7, zorder=2)
    a.annotate("carro", (0, frente[0] + 0.9), xytext=(-8.0, 2.4), textcoords="data", fontsize=8.5, color=TINTA,
               ha="center", va="center", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9),
               arrowprops=dict(arrowstyle="-", lw=0.5, color=TINTA2, shrinkB=3))
    a.set_ylabel("à frente do carro (m)")
    a.set_xlabel("para o lado (m)")
    a.set_title("(a) O quadro visto de cima", pad=6)

    fundo = ret & ~lab
    pint = ret & lab
    b.axhspan(limiar, 1.0, color=ABSOLUTO, alpha=0.10, lw=0, zorder=0)
    b.scatter(ys[fundo], sub[fundo], s=2.5, c=APAGADA, linewidths=0, alpha=0.6, rasterized=True)
    b.scatter(ys[pint], sub[pint], s=8.0, c=ACERTO, linewidths=0, rasterized=True, zorder=4)
    b.set_xlim(lat, -lat)
    b.set_ylim(0, 1.0)
    b.xaxis.set_major_locator(MultipleLocator(5))
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
    eixo_decimal(b, "y", 1)
    for valor, estilo, cor, rotulo in ((med, (0, (1.5, 1.5)), TINTA, "mediana: o asfalto típico"),
                                       (robusto, (0, (4, 2)), TINTA, "limiar calculado"),
                                       (cfg.t_min, "-", ABSOLUTO, "valor mínimo: o corte usado")):
        b.axhline(valor, color=cor, lw=0.9, ls=estilo, zorder=3)
        b.annotate(rotulo, (lat, valor), xytext=(3, 1.5), textcoords="offset points", ha="left", va="bottom",
                   fontsize=8.5, color=TINTA2, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    b.text(lat - 0.4, 0.97, "acima do corte: candidatas a pintura", ha="left", va="top", fontsize=8.5, color=ABSOLUTO)
    # as duas linhas da faixa do carro: os grupos de pintura mais perto do centro, um de cada lado
    alvos = []
    for lado in (1, -1):
        sel = pint & (lado * ys > 0) & (np.abs(ys) < 3.0)
        if sel.any():
            i = np.argmax(np.where(sel, sub, -1))
            alvos.append((ys.flat[i], sub.flat[i]))
    for yv, vv in alvos:
        b.annotate("", (yv, vv), xytext=(0, 0.765), textcoords="data",
                   arrowprops=dict(arrowstyle="-", lw=0.5, color=ACERTO, shrinkA=0, shrinkB=2))
    if alvos:
        b.text(0, 0.775, "linhas da faixa do carro", ha="center", va="bottom", fontsize=8.5, color=ACERTO,
               bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    b.set_xlabel("para o lado (m)")
    b.set_ylabel("Refletividade (luz que volta)")
    b.set_title(f"(b) Células da banda de {num(banda[0], 0)} a {num(banda[1], 0)} m", pad=6)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    itens = [Line2D([], [], ls="", marker="o", ms=3.5, color=APAGADA, label="célula com pontos (no mapa, mais escura = mais luz)"),
             Line2D([], [], ls="", marker="o", ms=3.5, color=ACERTO, label="célula marcada à mão como pintura"),
             Patch(color=ABSOLUTO, alpha=0.3, lw=0, label="banda de distância analisada em (b)")]
    fig.legend(handles=itens, loc="lower center", ncol=2, fontsize=8.5, frameon=False, handletextpad=0.3,
               columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    salvar(fig, "perfil_refletividade", {
        "trajeto": trace, "quadro": k, "conjunto": "validation", "banda_m": list(banda),
        "celulas_com_retorno": int(ret.sum()), "celulas_pintura": int(pint.sum()),
        "mediana": med, "mad": mad, "k_mad": cfg.k_mad, "limiar_robusto": robusto, "piso": cfg.t_min,
        "limiar_final": limiar, "pintura_acima": int((pint & (sub >= limiar)).sum()),
        "fundo_acima": int((fundo & (sub >= limiar)).sum()),
        "fundo_acima_alem_3_5m": int((fundo & (sub >= limiar) & (np.abs(ys) > 3.5)).sum()),
        "fontes_sha256": {str(q.relative_to(WS)): hashlib.sha256(q.read_bytes()).hexdigest()
                          for q in (fr.input_path, fr.target_path)}})


def fig_ativacao():
    """Funções de ativação usadas na rede: ReLU nas camadas internas e sigmoide na saída."""
    z = np.linspace(-4, 4, 400)
    fig, (a, b) = plt.subplots(1, 2, figsize=(LARGURA, 2.0))
    margens(fig, esq=0.45, dir=0.15, inf=0.42, sup=0.28, wspace=0.32)
    a.plot(z, np.maximum(z, 0), color=REDE, lw=1.5)
    a.set_title("(a) ReLU: $\\max(z, 0)$")
    b.plot(z, 1 / (1 + np.exp(-z)), color=REDE, lw=1.5)
    b.set_title("(b) Sigmoide: $1/(1 + e^{-z})$")
    for ax in (a, b):
        ax.axhline(0, color=EIXO, lw=0.6, zorder=1)
        ax.axvline(0, color=EIXO, lw=0.6, zorder=1)
        ax.set_xlabel("$z$")
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
    a.set_ylim(-0.3, 4.2)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, 0)))
    b.set_ylim(-0.05, 1.05)
    b.yaxis.set_major_locator(MultipleLocator(0.5))
    eixo_decimal(b, "y", 1)
    salvar(fig, "funcoes_ativacao", {"funcoes": ["ReLU", "sigmoide"], "intervalo_z": [-4, 4]})


FIGURAS = {"curvas": fig_curvas, "passos": fig_passos, "nuvem_celula_bev": fig_nuvem_celula_bev,
           "refletividade": fig_refletividade, "tempos": fig_tempos, "quadros": fig_quadros,
           "diferencas": fig_diferencas, "estacoes": fig_estacoes, "trajetos": fig_trajetos,
           "perfil": fig_perfil, "ativacao": fig_ativacao}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so", default="", help="nomes separados por vírgula: " + ", ".join(FIGURAS))
    a = ap.parse_args()
    nomes = [n for n in a.so.split(",") if n] or list(FIGURAS)
    estilo()
    for n in nomes:
        FIGURAS[n]()


if __name__ == "__main__":
    main()
