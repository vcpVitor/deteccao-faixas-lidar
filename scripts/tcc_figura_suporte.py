#!/usr/bin/env python3
"""Figura do suporte do OT128 para o TCC: vistas isométrica e lateral do modelo CAD (Lidar no bagageiro v45), sem a
câmera ZED 2i, que pertence a outro projeto do laboratório, e com os feixes extremos do OT128 (-25° e +15°) na lateral.

Lê a malha gerada por results/hardware/montagem_bagageiro_20261105/step_malha.py (fora do git, em data/cad/).
Uso: .venv/bin/python scripts/tcc_figura_suporte.py
Saída: results/figuras_tcc/suporte_cad.pdf e .json
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "scripts"))

import tcc_figuras as tf  # noqa: E402  (estilo, margens e salvar das figuras do TCC; já usa o backend pgf)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

MALHA = WS / "data/cad/montagem_bagageiro_v45/malha.npz"
MEDIDAS = WS / "results/hardware/montagem_bagageiro_20261105/medidas.json"
CORES = {"Bagageiro": "#a9a8a1", "Torre 80×80": "#6f6e69", "Esticadores": "#c9a46a", "Suporte do LiDAR": "#52514e",
         "OT128": tf.REDE}
ROTULOS = {"Bagageiro": "cesto", "Torre 80×80": "torre de 80 × 80 mm", "Esticadores": "esticadores",
           "Suporte do LiDAR": "suporte do sensor", "OT128": "OT128"}
Z_OPTICO = 729.0 - 132.3 + 84.66   # centro óptico do OT128, como em vistas_npz.py (manual: 84,66 mm acima da base)
R_OPTICO = 39.53
Z_ORIGEM = 685.0


def desenha(ax, xyz, tris, grupos, nomes, olhar, cima):
    d = np.asarray(olhar, float) / np.linalg.norm(olhar)
    dir_ = np.cross(d, cima)
    dir_ /= np.linalg.norm(dir_)
    up = np.cross(dir_, d)
    p = xyz[tris]
    u, v, prof = p @ dir_, p @ up, (p @ d).mean(axis=1)
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    luz = -d + 0.6 * up + 0.3 * dir_
    luz /= np.linalg.norm(luz)
    sombra = 0.45 + 0.55 * np.abs(nrm @ luz)
    from matplotlib.colors import to_rgb
    base = np.array([to_rgb(CORES.get(nomes[g], "#000000")) for g in range(len(nomes))])[grupos]
    cor = np.clip(base * sombra[:, None], 0, 1)
    ordem = np.argsort(-prof)
    pol = np.stack([u, v], axis=-1)[ordem]
    ax.add_collection(PolyCollection(pol, facecolors=cor[ordem], edgecolors=cor[ordem], linewidths=0.1,
                                     rasterized=True))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")


def main():
    tf.estilo()
    m = np.load(MALHA)
    xyz, tris = m["xyz"], m["tris"]
    nomes = [str(n) for n in m["grupos"]]
    grupos = m["grupos_vol"][m["vol"]]
    fora = nomes.index("ZED 2i e base")
    manter = grupos != fora
    tris, grupos = tris[manter], grupos[manter]

    altura = 2.3
    fig = plt.figure(figsize=(tf.LARGURA, altura))
    a = fig.add_axes([0.02, 0.36 / altura, 2.55 / tf.LARGURA, (altura - 0.68) / altura])
    b = fig.add_axes([2.75 / tf.LARGURA, 0.36 / altura, 3.5 / tf.LARGURA, (altura - 0.68) / altura])
    desenha(a, xyz, tris, grupos, nomes, (1, 1, -0.8), (0, 0, 1))
    desenha(b, xyz, tris, grupos, nomes, (0, 1, 0), (0, 0, 1))
    for ax, x, titulo in ((a, 0.02, "(a) Vista isométrica"), (b, 2.75, "(b) Vista lateral, frente à esquerda")):
        ax.set_anchor("S")
        fig.text(x / tf.LARGURA + 0.005, 1 - 0.2 / altura, titulo, fontsize=10, va="center")
    for sinal in (-1, 1):                                  # feixes extremos dos dois lados do sensor
        x0 = sinal * R_OPTICO
        for ang, t1 in ((-25.016, 1250), (15.0, 520)):
            t = np.array([0, t1])
            b.plot(x0 + sinal * t, Z_OPTICO + t * math.tan(math.radians(ang)), color=tf.ABSOLUTO, lw=0.8,
                   ls=(0, (3, 2)), zorder=5)
    b.annotate("$-25^\\circ$", (-R_OPTICO - 1250, Z_OPTICO - 1250 * math.tan(math.radians(25.016))),
               xytext=(3, -3), textcoords="offset points", fontsize=8.5, color=tf.TINTA2, va="top")
    b.annotate("$+15^\\circ$", (-R_OPTICO - 520, Z_OPTICO + 520 * math.tan(math.radians(15))),
               xytext=(-3, 0), textcoords="offset points", fontsize=8.5, color=tf.TINTA2, ha="right", va="center")
    b.plot([0], [Z_ORIGEM], "o", ms=3, color=tf.TINTA, zorder=6)
    b.set_xlim(-1350, 1350)
    b.set_ylim(-20, 920)
    fig.legend(handles=[Patch(color=CORES[k], label=ROTULOS[k]) for k in CORES], loc="lower center", ncol=5,
               fontsize=8.5, handlelength=1.2, columnspacing=1.2)
    sha = hashlib.sha256(MALHA.read_bytes()).hexdigest()
    tf.salvar(fig, "suporte_cad", {
        "origem": "modelo CAD 'Lidar no bagageiro v45' (laboratório), malha de data/cad/montagem_bagageiro_v45/",
        "malha_sha256": sha, "triangulos_desenhados": int(len(tris)), "excluido": "ZED 2i e base (outro projeto)",
        "origem_ot128_mm": Z_ORIGEM, "feixes_graus": [-25.016, 15.0], "medidas": str(MEDIDAS.relative_to(WS))},
        codigo=("scripts/tcc_figura_suporte.py", "scripts/tcc_figuras.py",
                "results/hardware/montagem_bagageiro_20261105/vistas_npz.py"))


if __name__ == "__main__":
    main()
