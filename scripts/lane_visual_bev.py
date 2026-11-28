#!/usr/bin/env python3
"""Ilustra a conversão OT128 → BEV com retornos reais e valida um pixel.

Não executa detectores. Usa a mesma ``points_to_bev`` da preparação do modelo:
grade de 4 cm, menor refletividade da célula e float16(byte/255), sem filtro z.
O plano da bancada serve para alinhar as coordenadas; não remove objetos.

Uso: .venv/bin/python scripts/lane_visual_bev.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from scripts.lane_bench import load_revolutions  # noqa: E402
from ot128.lanes.bev import (  # noqa: E402
    PANDAR128_GRID, RoadFrame, points_to_bev, reflectivity_unit,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", type=Path, default=Path(
        "/mnt/c/ot128/sessions/20261014_182117Z_pessoas_andando/ot128/ot128.pcap"))
    ap.add_argument("--summary", type=Path, default=WS / "results/lanes/bancada_teste_seco_pessoas/resumo.json")
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--out", type=Path, default=WS / "results/lanes/visual_comparacao")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm
    from matplotlib.patches import Rectangle

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.labelcolor": "#34445a",
        "text.color": "#15263d", "axes.edgecolor": "#a4afbc",
        "figure.facecolor": "#f3f6fa", "axes.facecolor": "white",
        "savefig.facecolor": "#f3f6fa", "grid.color": "#dce3eb",
    })
    meta = json.loads(args.summary.read_text())
    xyz, refl, revs = load_revolutions(args.capture, args.frames)
    frame = RoadFrame.from_ground(np.array(meta["floor_normal_sensor"]), meta["sensor_height_m"],
                                  meta.get("forward_azimuth_deg", 0.0))
    p = frame.apply(xyz)
    g = PANDAR128_GRID
    bev, count = points_to_bev(xyz, refl, frame, g)  # padrão: z_band=None
    rows, cols, inside = g.cell_of(p[:, 0], p[:, 1])
    assert int(count.sum()) == int(inside.sum())
    assert bev.shape == (768, 1024) and g.core_shape == (750, 1000)

    # Uma célula real próxima do piso, com poucos retornos e bytes diferentes.
    # Agrupar os índices evita procurar todos os pontos repetidamente.
    flat = rows * g.shape[1] + cols
    valid_ids = np.flatnonzero(inside)
    ordered = valid_ids[np.argsort(flat[valid_ids], kind="stable")]
    keys, starts, sizes = np.unique(flat[ordered], return_index=True, return_counts=True)
    choices = []
    for key, start, size in zip(keys, starts, sizes):
        if not 3 <= size <= 7:
            continue
        ids = ordered[start:start + size]
        r, c = divmod(int(key), g.shape[1])
        x, y = g.to_metric(r, c)
        b = refl[ids]
        if 1 < x < 5 and abs(y) < 3 and np.max(np.abs(p[ids, 2])) < 0.1 and b.min() > 0:
            choices.append((int(b.max()) - int(b.min()), r, c, ids))
    if not choices:
        raise RuntimeError("Nenhuma célula didática com 3–7 retornos junto ao piso nesta captura.")
    _, er, ec, ids = max(choices, key=lambda item: item[0])
    bytes_cell = refl[ids]
    expected = np.float32(np.float16(float(bytes_cell.min()) / 255.0))
    assert bev[er, ec] == expected
    assert int(count[er, ec]) == len(ids)
    assert np.all(rows[ids] == er) and np.all(cols[ids] == ec)
    cx, cy = (float(v) for v in g.to_metric(er, ec))
    x0, x1 = cx - g.cell / 2, cx + g.cell / 2
    y0, y1 = cy - g.cell / 2, cy + g.cell / 2
    norm = PowerNorm(gamma=0.35, vmin=0, vmax=255)
    rng = np.random.default_rng(128)
    display_ids = rng.choice(len(xyz), min(25000, len(xyz)), replace=False)

    def mark_cell(ax):
        ax.add_patch(Rectangle((x0, y0), g.cell, g.cell, fill=False,
                               edgecolor="#07a6c6", linewidth=2.2, zorder=5))

    def xy_labels(ax):
        ax.set_xlabel("x à frente (m)")
        ax.set_ylabel("y à esquerda (m)")
        ax.set_aspect("equal")

    fig = plt.figure(figsize=(16, 11.6))
    fig.suptitle("Da nuvem de pontos à imagem vista de cima (BEV)", fontsize=22, fontweight="bold", y=0.975)
    fig.text(0.5, 0.935,
             f"OT128 real · bancada do laboratório · {revs} volta completa · {len(xyz):,} retornos".replace(",", "."),
             ha="center", fontsize=12)

    ax = fig.add_axes([0.06, 0.56, 0.36, 0.32], projection="3d")
    q = xyz[display_ids]
    ax.scatter(q[:, 0], q[:, 1], q[:, 2], c=refl[display_ids], cmap="magma", norm=norm,
               s=1.1, alpha=0.70, rasterized=True)
    ax.set(xlim=(-4, 4), ylim=(-0.5, 6), zlim=(-1.3, 2), xlabel="X sensor (direita)",
           ylabel="Y sensor (frente)", zlabel="Z sensor (altura)")
    ax.view_init(elev=26, azim=-58)
    ax.set_box_aspect((8, 6.5, 3.3))
    ax.set_title("1  Nuvem 3D: cada ponto traz X, Y, Z e refletividade", pad=16)
    fig.text(0.075, 0.51, "Pontos mostrados: amostra visual de 25 mil; cálculo usa todos.", fontsize=10)

    ax = fig.add_axes([0.54, 0.56, 0.32, 0.32])
    view = (p[:, 0] >= 0) & (p[:, 0] < 6) & (np.abs(p[:, 1]) <= 4)
    vis = np.flatnonzero(view)
    if len(vis) > 35000:
        vis = rng.choice(vis, 35000, replace=False)
    sc = ax.scatter(p[vis, 0], p[vis, 1], c=refl[vis], cmap="magma", norm=norm,
                    s=0.6, alpha=0.8, rasterized=True)
    ax.set(xlim=(0, 6), ylim=(-3, 3))
    xy_labels(ax)
    ax.set_title("2  Alinhar com a via e projetar no plano XY", pad=14)
    fig.text(0.54, 0.515, "p_via = R · p_sensor + t; projeção usa x e y.\nO plano corrige a inclinação. Objetos altos também entram.",
             fontsize=10, va="top")
    fig.colorbar(sc, cax=fig.add_axes([0.88, 0.56, 0.012, 0.32]), label="Refletividade (byte 0–255)")

    ax = fig.add_axes([0.06, 0.16, 0.36, 0.29])
    half = 0.10
    close = (np.abs(p[:, 0] - cx) <= half) & (np.abs(p[:, 1] - cy) <= half)
    ax.scatter(p[close, 0], p[close, 1], c=refl[close], cmap="magma", norm=norm, s=34,
               edgecolors="white", linewidths=0.4, zorder=3)
    mark_cell(ax)
    ax.set(xlim=(cx - half, cx + half), ylim=(cy - half, cy + half))
    ax.set_xticks(np.arange(x0 - 2 * g.cell, x1 + 2.1 * g.cell, g.cell))
    ax.set_yticks(np.arange(y0 - 2 * g.cell, y1 + 2.1 * g.cell, g.cell))
    ax.grid(True)
    xy_labels(ax)
    ax.tick_params(labelsize=8)
    ax.set_title("3  Dividir o plano XY em células de 4 cm × 4 cm", pad=14)
    fig.text(0.075, 0.105, f"Cada quadrado vira 1 pixel. A célula azul contém {len(ids)} retornos.\nVários pontos podem cair na mesma célula, com alturas diferentes.",
             fontsize=10, va="top")

    ax = fig.add_axes([0.54, 0.16, 0.32, 0.29])
    pt, pl = g.pad[0][0], g.pad[1][0]
    rh, cw = g.core_shape
    core = bev[pt:pt + rh, pl:pl + cw]
    img = ax.imshow(core, origin="upper", extent=(g.x_min, g.x_max, g.y_min, g.y_max),
                    cmap="gray", norm=PowerNorm(gamma=0.35, vmin=0, vmax=1), interpolation="nearest")
    ax.set(xlim=(0, 6), ylim=(-3, 3))
    xy_labels(ax)
    ax.set_title("4  Imagem: 1 valor de refletividade por célula", pad=14)
    fig.text(0.54, 0.105, "Recorte ampliado da imagem de entrada, sem detecção de faixas.\nPixel = menor float16(byte/255) dos retornos; sem ponto = 0.",
             fontsize=10, va="top")
    fig.colorbar(img, cax=fig.add_axes([0.88, 0.16, 0.012, 0.29]), label="Valor do pixel (0–1)")
    inset = fig.add_axes([0.425, 0.28, 0.08, 0.10])
    inset.imshow(bev, cmap="gray", norm=PowerNorm(gamma=0.35, vmin=0, vmax=1), interpolation="nearest")
    inset.add_patch(Rectangle((pl, pt), cw, rh, fill=False, ec="#24bad7", lw=0.8))
    inset.set_title("Tensor inteiro\n768 × 1024", fontsize=8, pad=5)
    inset.set_xticks([])
    inset.set_yticks([])

    fig.text(0.06, 0.043,
             "Grade inteira: 0–40 m à frente × −15 a +15 m lateral → 750 linhas × 1000 colunas. "
             "Zeros na borda (padding): +9/+9 linhas e +12/+12 colunas.", fontsize=10)
    fig.text(0.06, 0.018,
             "Cores/brilho com contraste γ=0,35 só para enxergar os retornos nesta figura; "
             "os valores usados pelo código não mudam. Fonte: captura pessoas_andando, 14/10/2026.", fontsize=9, color="#526276")
    fig.savefig(args.out / "01_nuvem_para_bev.png", dpi=160)
    plt.close(fig)

    fig = plt.figure(figsize=(16, 8.0))
    gs = fig.add_gridspec(1, 3, left=0.05, right=0.97, bottom=0.16, top=0.80,
                         width_ratios=(1.0, 1.03, 1.22), wspace=0.26)
    fig.suptitle(f"Como {len(ids)} retornos reais viram 1 pixel", fontsize=22, fontweight="bold", y=0.96)
    fig.text(0.5, 0.90, "Exemplo calculado no mesmo quadro OT128 · índice da matriz começa em zero", ha="center", fontsize=12)
    ax = fig.add_subplot(gs[0])
    ax.scatter(p[close, 0], p[close, 1], c=refl[close], cmap="magma", norm=norm, s=35,
               edgecolors="white", linewidths=0.6, zorder=3)
    mark_cell(ax)
    ax.scatter(p[ids, 0], p[ids, 1], s=55, facecolors="none", edgecolors="#05a5c2", zorder=5)
    for k, idx in enumerate(ids):
        ax.annotate(chr(65 + k), (p[idx, 0], p[idx, 1]), xytext=(5, 6), textcoords="offset points",
                    fontsize=10, fontweight="bold", color="#00788f")
    ax.set(xlim=(cx - 0.075, cx + 0.075), ylim=(cy - 0.075, cy + 0.075))
    ax.set_xticks(np.arange(x0 - 2 * g.cell, x1 + 2.1 * g.cell, g.cell))
    ax.set_yticks(np.arange(y0 - 2 * g.cell, y1 + 2.1 * g.cell, g.cell))
    ax.set_xlim(cx - 0.075, cx + 0.075)
    ax.set_ylim(cy - 0.075, cy + 0.075)
    ax.grid(True)
    xy_labels(ax)
    ax.tick_params(labelsize=8)
    ax.set_title("1  Agrupar por posição", pad=15)
    fig.text(0.05, 0.14, f"Célula destacada: {x0:.3f} ≤ x < {x1:.3f} m\n"
             f"                         {y0:.3f} < y ≤ {y1:.3f} m\n"
             "A altura não escolhe a célula.", fontsize=10, va="top")

    ax = fig.add_subplot(gs[1])
    ax.axis("off")
    ax.set_title("2  Ler os retornos da célula", pad=15)
    data = [[chr(65 + k), f"{p[idx, 0]:.4f}", f"{p[idx, 1]:.4f}", f"{p[idx, 2]:+.4f}", str(int(refl[idx]))]
            for k, idx in enumerate(ids)]
    table = ax.table(cellText=data, colLabels=["Ponto", "x (m)", "y (m)", "z (m)", "Byte"],
                     bbox=[-0.03, 0.48, 1.08, 0.43], cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d8e1eb")
        if r == 0:
            cell.set_facecolor("#17334e")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#ffffff" if r % 2 else "#eaf0f6")
    ax.text(0, 0.40, "Coordenadas já alinhadas com a via.\nNeste exemplo os pontos estão perto do piso;\na preparação padrão inclui todas as alturas.",
            transform=ax.transAxes, fontsize=10, va="top", linespacing=1.6)
    ax.text(0, 0.20, f"Bytes observados: {', '.join(str(int(v)) for v in bytes_cell)}\n"
            f"Menor byte: {int(bytes_cell.min())}", transform=ax.transAxes, fontsize=12, va="top",
            bbox={"boxstyle": "round,pad=0.7", "facecolor": "#e5f6fa", "edgecolor": "#8dccd8"})

    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    ax.set_title("3  Gravar o valor no pixel", pad=15)
    ax.text(0, 0.91,
            "linha = floor((15 − y) / 0,04) + 9\n"
            "coluna = floor(x / 0,04) + 12\n\n"
            f"→ linha {er}, coluna {ec} (inclui padding)\n\n"
            "Normalizar cada byte: byte / 255\n"
            "Arredondar como no treino: float16\n"
            "Reduzir a célula: menor valor\n\n"
            f"{int(bytes_cell.min())}/255 = {int(bytes_cell.min()) / 255:.8f}\n"
            f"float16 → {float(expected):.8f}",
            transform=ax.transAxes, fontsize=11, va="top", linespacing=1.55)
    ax.text(0.01, 0.10, f"BEV[{er}, {ec}] = {float(bev[er, ec]):.8f}", transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top",
            bbox={"boxstyle": "round,pad=0.7", "facecolor": "#17334e", "edgecolor": "#17334e"}, color="white")
    fig.text(0.05, 0.055,
             "A redução é min, não média ou máximo. Essa é a entrada reproduzida neste projeto para o modelo Pandar128; "
             "não é uma regra universal para todo BEV.", fontsize=10)
    fig.text(0.05, 0.025,
             "Sem retorno, o pixel recebe 0. Um retorno com byte 0 também pode produzir pixel 0; "
             "a matriz de contagem distingue esses casos. Valores verificados contra points_to_bev.",
             fontsize=9, color="#526276")
    fig.savefig(args.out / "02_celula_bev.png", dpi=160)
    plt.close(fig)

    proof = {
        "capture": str(args.capture), "revolutions": revs, "points": len(xyz),
        "alignment_summary": str(args.summary),
        "alignment": {"normal_input_rounded_in_summary": meta["floor_normal_sensor"],
                      "height_m_input_rounded_in_summary": meta["sensor_height_m"],
                      "R": frame.R.tolist(), "t": frame.t.tolist()},
        "preparation": {"function": "ot128.lanes.bev.points_to_bev", "z_band": None,
                        "cell_m": g.cell, "core_shape_rows_cols": list(g.core_shape),
                        "tensor_shape_rows_cols": list(g.shape), "pad": g.pad,
                        "x_range_m": [g.x_min, g.x_max], "y_range_m": [g.y_min, g.y_max],
                        "normalization": "float32(float16(byte / 255))", "reduce": "min"},
        "occupied_cells": int(np.count_nonzero(count)), "points_inside_grid": int(inside.sum()),
        "pixel_example": {"row": er, "column": ec, "count": len(ids),
                          "aligned_xyz_m": p[ids].tolist(), "bytes": bytes_cell.astype(int).tolist(),
                          "normalized_values": reflectivity_unit(bytes_cell).tolist(),
                          "actual_pixel": float(bev[er, ec]), "expected_pixel": float(expected),
                          "verified_exactly": bool(bev[er, ec] == expected)},
        "display_only": {"reflectivity_gamma": 0.35, "xy_crop_m": [0, 6, -3, 3],
                         "cloud_3d_sample_points": len(display_ids)},
        "limitations": ["Cena de bancada; não é validação rodoviária nem comparação de detectores.",
                        "Plano reutilizado do resumo existente; normal e altura estavam arredondadas.",
                        "Uma volta; figuras ampliam um recorte da grade, sem mudar a resolução."]}
    (args.out / "bev_visual_resumo.json").write_text(json.dumps(proof, indent=2, ensure_ascii=False) + "\n")
    np.savez_compressed(args.out / "bev_visual_dados.npz", bev=bev, count=count)
    print(json.dumps({"out": str(args.out), "points": len(xyz), "occupied_cells": proof["occupied_cells"],
                      "pixel": proof["pixel_example"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
