#!/usr/bin/env python3
"""Estudo 2: compara o offset lateral do LiDAR (tradicional e rede) com o do sistema de faixa de série do carro.

Entradas:
  --lidar   quadros.csv de scripts/lane_field.py --preset rua --offset-x <x da câmera> (colunas host_s, t_s,
            classico_offset_m, rede_offset_m e, com --classico ambos, razao_offset_m)
  --camera  CSV exportado pelo laboratório com, no mínimo, uma coluna de tempo e uma de offset (nomes em
            --cam-tempo e --cam-offset); --cam-escala e --cam-sinal ajustam unidade e convenção
  --imu     imu.csv de scripts/lane_field.py (giroscópio do OT128), para a sincronia pelo yaw rate
Tempo: --tempo abs (host_s do LiDAR × tempo absoluto da câmera, em s desde 1970) ou rel (os dois a partir do
início). O atraso residual entre os relógios (--sincronia):
  yaw    : yaw rate do carro (--cam-yaw) × giroscópio do OT128 (eixo Z). Independe das faixas, então não infla a
           concordância; o sinal da convenção do carro é escolhido pela maior correlação. Padrão com --imu e --cam-yaw.
  offset : correlação dos próprios offsets (rede, ou o tradicional). Mede o atraso nos mesmos dados da
           concordância: otimista; use --trecho-atraso para estimá-lo só numa manobra de calibração.
  fixo   : --atraso, medido à parte.
--trecho-atraso T0:T1 (s desde o início do LiDAR) restringe a estimativa a esse trecho e o tira da concordância.
--max-lacuna evita interpolar a câmera sobre trechos sem faixa; --cam-qualidade/--cam-qualidade-min tratam
amostras de baixa confiança como "câmera sem faixa".

Saída em results/lanes/comparacao_<rótulo>/ (ou --out): linha_do_tempo.png, bland_altman.png,
serie_alinhada.csv e resumo.json (sincronia, atraso, concordância e disponibilidade de cada sistema).
Concordância com a câmera não é erro contra a verdade: a câmera também estima o offset.

Uso:
  .venv/bin/python scripts/lane_offset_compare.py --lidar results/lanes/campo_rua_x/quadros.csv \\
      --imu results/lanes/campo_rua_x/imu.csv --camera camera.csv --cam-tempo tempo_s --cam-offset offset_m \\
      --cam-yaw yaw_rate --cam-yaw-escala 57.2958 --tempo abs --trecho-atraso 0:40 --rotulo rua_reta
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.lanes.offset import agreement, bin_mean, estimate_lag, interp_gaps  # noqa: E402

DETS = ("classico", "razao", "rede")
ROTULO = {"classico": "LiDAR — tradicional", "razao": "LiDAR — tradicional (razão)", "rede": "LiDAR — rede"}
COR = {"classico": "tab:orange", "razao": "tab:red", "rede": "tab:blue"}


def coluna(linhas, nome):
    return np.array([float(r[nome]) if r.get(nome, "") not in ("", None) else np.nan for r in linhas])


def janela(texto: str, t_ini: float):
    if not texto:
        return None
    t0, t1 = (float(v) for v in texto.split(":"))
    return t_ini + t0, t_ini + t1


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lidar", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--imu", default="", help="imu.csv de scripts/lane_field.py (sincronia pelo yaw rate)")
    ap.add_argument("--cam-tempo", default="tempo_s")
    ap.add_argument("--cam-offset", default="offset_m")
    ap.add_argument("--cam-escala", type=float, default=1.0, help="multiplica o offset da câmera (ex.: 0.01 se vier em cm)")
    ap.add_argument("--cam-sinal", type=float, default=1.0, help="-1 se a câmera usar positivo com o carro à direita")
    ap.add_argument("--cam-yaw", default="", help="coluna do yaw rate do carro na exportação")
    ap.add_argument("--cam-yaw-escala", type=float, default=1.0, help="multiplica o yaw rate até °/s (57.2958 se rad/s)")
    ap.add_argument("--cam-qualidade", default="", help="coluna de qualidade/confiança da faixa na exportação")
    ap.add_argument("--cam-qualidade-min", type=float, default=None,
                    help="amostras com qualidade abaixo disso contam como câmera sem faixa")
    ap.add_argument("--tempo", choices=("abs", "rel"), default="abs")
    ap.add_argument("--sincronia", choices=("auto", "yaw", "offset", "fixo"), default="auto")
    ap.add_argument("--atraso", type=float, default=0.0, help="atraso fixo (s), com --sincronia fixo")
    ap.add_argument("--trecho-atraso", default="", help="T0:T1 em s desde o início do LiDAR (manobra de calibração)")
    ap.add_argument("--max-atraso", type=float, default=2.0)
    ap.add_argument("--max-lacuna", type=float, default=0.3, help="s; 0 = interpola sobre qualquer lacuna")
    ap.add_argument("--rotulo", default="comparacao")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    lid = list(csv.DictReader(open(a.lidar, newline="")))
    cam = list(csv.DictReader(open(a.camera, newline="")))
    tl = coluna(lid, "host_s" if a.tempo == "abs" else "t_s")
    tc = coluna(cam, a.cam_tempo)
    oc = coluna(cam, a.cam_offset) * a.cam_escala * a.cam_sinal
    if a.cam_qualidade and a.cam_qualidade_min is not None:
        oc[~(coluna(cam, a.cam_qualidade) >= a.cam_qualidade_min)] = np.nan
    imu = list(csv.DictReader(open(a.imu, newline=""))) if a.imu else []
    ti = coluna(imu, "host_s") if imu else np.zeros(0)
    if a.tempo == "rel":
        if imu:                                   # o IMU vem no relógio do host: leva para a base de t_s
            ti = ti - np.nanmedian(coluna(lid, "host_s") - coluna(lid, "t_s"))
        t0 = np.nanmin(tl)
        tl, ti, tc = tl - t0, ti - t0, tc - np.nanmin(tc)
    dets = [d for d in DETS if f"{d}_offset_m" in lid[0]]
    ol = {d: coluna(lid, f"{d}_offset_m") for d in dets}
    jan = janela(a.trecho_atraso, float(np.nanmin(tl)))

    def no_trecho(t):
        return np.ones(np.shape(t), bool) if jan is None else (t >= jan[0]) & (t <= jan[1])

    modo = a.sincronia
    if modo == "auto":
        modo = "yaw" if (imu and a.cam_yaw) else "offset"
    ref = "rede" if "rede" in ol and np.isfinite(ol["rede"]).sum() >= 30 else dets[0]
    m = no_trecho(tl)
    atraso_offset = estimate_lag(tl[m], ol[ref][m], tc, oc, max_lag=a.max_atraso)
    sinal_yaw = None
    if modo == "fixo":
        atraso, r, pares = a.atraso, float("nan"), 0
    elif modo == "yaw":
        if not (imu and a.cam_yaw):
            sys.exit("--sincronia yaw precisa de --imu e --cam-yaw")
        tb, gz = bin_mean(ti, coluna(imu, "gz_dps"), 0.02)
        mb = no_trecho(tb)
        yc = coluna(cam, a.cam_yaw) * a.cam_yaw_escala
        cand = {s: estimate_lag(tb[mb], gz[mb], tc, s * yc, max_lag=a.max_atraso) for s in (1.0, -1.0)}
        sinal_yaw = max(cand, key=lambda s: cand[s][1])
        atraso, r, pares = cand[sinal_yaw]
    else:
        atraso, r, pares = atraso_offset
    oc_al = interp_gaps(tl, tc + atraso, oc, a.max_lacuna or None)
    fora = ~no_trecho(tl) if jan is not None else np.ones(tl.shape, bool)

    out = Path(a.out) if a.out else WS / "results/lanes" / f"comparacao_{a.rotulo}"
    out.mkdir(parents=True, exist_ok=True)
    resumo = {"lidar": a.lidar, "camera": a.camera, "imu": a.imu or None, "tempo": a.tempo, "sincronia": modo,
              "atraso_estimado_s": atraso, "correlacao": r, "pares_no_ajuste": pares,
              "trecho_atraso_s": list(jan) if jan else None,
              "atraso_definicao": "somado aos instantes da câmera; negativo = câmera atrasada em relação ao LiDAR",
              "atraso_por_offset_s": {"valor": atraso_offset[0], "correlacao": atraso_offset[1], "serie": ref},
              "sinal_yaw_camera": sinal_yaw, "max_lacuna_s": a.max_lacuna,
              "convencao": "offset positivo com o carro à esquerda do centro da faixa",
              "quadros_na_concordancia": int(fora.sum()),
              "disponibilidade": {"camera": float(np.isfinite(oc_al[fora]).mean()),
                                  **{d: float(np.isfinite(v[fora]).mean()) for d, v in ol.items()}},
              "concordancia_com_camera": {d: agreement(v[fora], oc_al[fora]) for d, v in ol.items()},
              "lidar_responde_camera_nao": {d: int((np.isfinite(v) & ~np.isfinite(oc_al))[fora].sum())
                                            for d, v in ol.items()},
              "camera_responde_lidar_nao": {d: int((~np.isfinite(v) & np.isfinite(oc_al))[fora].sum())
                                            for d, v in ol.items()}}
    if modo == "offset" and jan is None:
        resumo["aviso"] = ("atraso estimado nos mesmos dados da concordância: resultado otimista; prefira "
                           "--sincronia yaw ou --trecho-atraso com uma manobra de calibração")
    with open(out / "serie_alinhada.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "no_trecho_atraso", "camera_offset_m"] + [f"{d}_offset_m" for d in dets])
        for i in range(len(tl)):
            w.writerow([f"{tl[i]:.6f}", int(not fora[i])] +
                       ["" if np.isnan(v) else f"{v:.3f}" for v in (oc_al[i], *(ol[d][i] for d in dets))])
    json.dump(resumo, open(out / "resumo.json", "w"), indent=1, ensure_ascii=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = np.nanmin(tl)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    if jan is not None:
        ax.axvspan(jan[0] - t0, jan[1] - t0, color="0.9", label="trecho do atraso (fora da concordância)")
    ax.plot(tl - t0, oc_al, c="0.2", lw=2, label="câmera do carro")
    for d in dets:
        ax.plot(tl - t0, ol[d], c=COR[d], lw=1.2, ls="--" if d == "razao" else "-", label=ROTULO[d])
    ax.set_xlabel("tempo (s)")
    ax.set_ylabel("offset lateral (m)")
    ax.set_title(f"{a.rotulo}: atraso da câmera ajustado em {atraso * 1000:+.0f} ms (sincronia: {modo})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(out / "linha_do_tempo.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    fig, axs = plt.subplots(1, len(dets), figsize=(5.5 * len(dets), 4.5), sharey=True, squeeze=False)
    for ax, d in zip(axs[0], dets):
        mm = np.isfinite(ol[d]) & np.isfinite(oc_al) & fora
        g = resumo["concordancia_com_camera"][d]
        if mm.sum() > 1:
            ax.scatter(0.5 * (ol[d][mm] + oc_al[mm]), ol[d][mm] - oc_al[mm], s=6, alpha=0.5)
            for k, ls in (("vies_m", "-"), ("limite_inferior_m", "--"), ("limite_superior_m", "--")):
                ax.axhline(g[k], c="k", ls=ls, lw=1)
        ax.set_title(f"{ROTULO[d]}: Bland–Altman (n = {g['n']})")
        ax.set_xlabel("média dos dois (m)")
        ax.grid(alpha=0.3)
    axs[0][0].set_ylabel("LiDAR − câmera (m)")
    fig.savefig(out / "bland_altman.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({k: resumo[k] for k in ("sincronia", "atraso_estimado_s", "correlacao", "disponibilidade",
                                             "concordancia_com_camera")}, indent=1, ensure_ascii=False))
    print(f"Saída: {out}/")


if __name__ == "__main__":
    main()
