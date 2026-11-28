#!/usr/bin/env python3
"""Resumos por quadro de uma avaliação do estudo 1 (frames.csv de scripts/lane_eval_pandar128.py).

Para cada execução: tempo por quadro (máscara + etapa geométrica) com mediana, percentil 95, máximo, quantos
quadros passam de um limite (padrão 100 ms, o intervalo entre quadros a 10 Hz) e qual quadro é o máximo; e, por
trajeto, as somas de TP, FP e FN por célula. Os tempos não incluem decodificação, alinhamento ao chão nem montagem
da vista de cima, que no Pandar128 já vem pronta.

Uso:
  .venv/bin/python scripts/lane_frames_summary.py --dir results/lanes/estudo1_final
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.provenance import provenance  # noqa: E402

RUNS = ("classico_absoluto", "classico_razao", "rede")


def resumo(path: Path, limite_ms: float) -> dict:
    rows = list(csv.DictReader(open(path, newline="")))
    t = np.array([float(r["t_mask_ms"]) + float(r["t_fit_ms"]) for r in rows])
    i = int(np.argmax(t))
    por_trajeto = {}
    for r in rows:
        d = por_trajeto.setdefault(r["trace"], {"quadros": 0, "cell_tp": 0, "cell_fp": 0, "cell_fn": 0})
        d["quadros"] += 1
        for k in ("cell_tp", "cell_fp", "cell_fn"):
            d[k] += int(r[k])
    return {"quadros": len(rows),
            "tempo_ms": {"mediana": float(np.median(t)), "p95": float(np.percentile(t, 95)), "maximo": float(t[i]),
                         f"acima_de_{limite_ms:g}ms": int((t > limite_ms).sum()),
                         "quadro_do_maximo": {"ordem": i, "trace": rows[i]["trace"], "k": int(rows[i]["k"]),
                                              "t_mask_ms": float(rows[i]["t_mask_ms"])}},
            "por_trajeto": por_trajeto}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/lanes/estudo1_final")
    ap.add_argument("--limite-ms", type=float, default=100.0)
    a = ap.parse_args()
    base = Path(a.dir) if Path(a.dir).is_absolute() else WS / a.dir
    out = {"date": str(date.today()), "dir": a.dir, "limite_ms": a.limite_ms,
           "nota": "tempo = máscara + etapa geométrica; sem decodificação, alinhamento ao chão e montagem da BEV",
           "procedencia": provenance(WS, ("scripts/lane_frames_summary.py",)),
           "execucoes": {r: resumo(base / r / "frames.csv", a.limite_ms) for r in RUNS}}
    json.dump(out, open(base / "resumo_quadros.json", "w"), indent=1, ensure_ascii=False)
    for r, d in out["execucoes"].items():
        t = d["tempo_ms"]
        print(f"{r}: mediana {t['mediana']:.1f} | p95 {t['p95']:.1f} | máximo {t['maximo']:.1f} | "
              f"acima de {a.limite_ms:g} ms: {t[f'acima_de_{a.limite_ms:g}ms']}")
    print(f"saída: {base / 'resumo_quadros.json'}")


if __name__ == "__main__":
    main()
