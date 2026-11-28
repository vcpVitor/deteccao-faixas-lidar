#!/usr/bin/env python3
"""Consolida estatísticas do TCC a partir dos CSVs preservados, sem executar detectores."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
from ot128.provenance import provenance

BASE = WS / "results/lanes/estudo1_reproducao"
OUT = WS / "results/figuras_tcc/resumo_analitico.json"
METHODS = ("classico_absoluto", "classico_razao", "rede")
TRACES = {"seco": "Veh01_20230208_105703_008", "chuva": "Veh01_20231019_114352_021",
          "urbano": "Veh01_20231110_131951_005"}


def read_rows(path):
    with path.open(newline="") as f:
        return {(r["trace"], int(r["k"])): r for r in csv.DictReader(f)}


def frame_f1(row):
    tp, fp, fn = [int(row["iam_" + k]) for k in ("tp", "fp", "fn")]
    den = 2 * tp + fp + fn
    return 2 * tp / den if den else float("nan")


def main():
    sources = {}
    tables = {}
    summaries = {}
    for suffix in ("", "_ext8m"):
        for method in METHODS:
            run = method + suffix
            path = BASE / run / "frames.csv"
            tables[run] = read_rows(path)
            summary_path = BASE / run / "summary.json"
            summaries[run] = json.loads(summary_path.read_text())
            for p in (path, summary_path):
                sources[str(p.relative_to(WS))] = hashlib.sha256(p.read_bytes()).hexdigest()
    common = {}
    for suffix, name in (("", "sem_extensao"), ("_ext8m", "extensao_8m")):
        valid = {m: {k for k, r in tables[m + suffix].items()
                     if r["gt_left_10m"] == "1" and r["gt_right_10m"] == "1"
                     and np.isfinite(float(r["center_err_10m"]))} for m in METHODS}
        keys = sorted(set.intersection(*valid.values()))
        common[name] = {"n": len(keys), "quadros": [[t, k] for t, k in keys], "metodos": {}}
        for m in METHODS:
            v = np.array([float(tables[m + suffix][k]["center_err_10m"]) for k in keys])
            common[name]["metodos"][m] = {"mediana_cm": float(np.median(v) * 100),
                                            "p95_cm": float(np.percentile(v, 95) * 100)}
    selected = {}
    for name, trace in TRACES.items():
        scores = []
        for key, row in tables["classico_absoluto"].items():
            if key[0] != trace:
                continue
            scores.append((key[1], float(np.mean([frame_f1(row), frame_f1(tables["rede"][key])]))))
        finite = [(k, s) for k, s in scores if np.isfinite(s)]
        median = float(np.median([s for _, s in finite]))
        distance = min(abs(v - median) for _, v in finite)
        chosen = min((item for item in finite if abs(abs(item[1] - median) - distance) <= 1e-12),
                     key=lambda item: item[0])
        selected[name] = {"trajeto": trace, "quadro": chosen[0], "n": len(finite),
                          "media_iam_f1": chosen[1], "mediana": median,
                          "quadros_indefinidos_excluidos": len(scores) - len(finite)}
    traces = {}
    first = summaries["classico_absoluto"]
    for trace in first["per_trace"]:
        traces[trace] = {"quadros": first["per_trace"][trace]["frames"],
                         "iam_f1": {m: summaries[m]["per_trace"][trace]["iam_f1"] for m in METHODS}}
    performance = {}
    for suffix, name in (("", "sem_extensao"), ("_ext8m", "extensao_8m")):
        performance[name] = {}
        for m in METHODS:
            center = summaries[m + suffix]["total"]["corridor"]["10m"]["center"]
            performance[name][m] = {"n_anotados": center["gt_frames"],
                "n_respostas": int(sum(np.isfinite(float(r["center_err_10m"])) for r in tables[m + suffix].values())),
                "disponibilidade": center["disponibilidade"], "sucesso": center["sucesso_conjunto"],
                "p50_cm": center["err_p50_m"]*100, "p95_cm": center["err_p95_m"]*100}
    out = {"procedencia": provenance(WS, ("scripts/tcc_resumo.py",)), "fontes_sha256": sources,
           "regra_comuns": "dois limites anotados e erro do centro finito nos três métodos; percentil linear; CSV em metros arredondado a 0,001",
           "regra_quadros": "quadro mais próximo da mediana da média de IAM-F1 de absoluta e rede no trajeto; exclui indefinidos; empate em distância até 1e-12 usa menor k",
           "comuns": common, "cenarios": selected, "por_trajeto": traces, "desempenho": performance}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
