#!/usr/bin/env python3
"""Sensibilidade do clássico, só no treino e na validação, sem carregar a grade inteira na RAM.

Reutiliza run_frame/summarize do avaliador; descarta máscaras e curvas após cada quadro.
Cada combinação é salva imediatamente e pode ser retomada. O teste não é aceito.
Uso: .venv/bin/python scripts/lane_tune_stream.py --workers 4
     .venv/bin/python scripts/lane_tune_stream.py --phase grades --grades grades.json --out <pasta nova>
(grades.json: {"absoluta": {"t_min": [...], "k_mad": [...], "c_min": [...], "ratio_min": [0.0]}, "razao": {...}})
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS / "scripts"))

from lane_eval_pandar128 import frames_with_data, run_frame, summarize
from ot128.lanes.bev import PANDAR128_GRID
from ot128.lanes.classic import CandidateConfig, candidate_mask
from ot128.lanes.geometry import CorridorConfig, FitConfig
from ot128.lanes.pandar128 import load_frame
from ot128.provenance import provenance

CODE = ("scripts/lane_tune_stream.py", "scripts/lane_eval_pandar128.py", "ot128/lanes/*.py")


def evaluate_frame(task):
    fr, gt, config = task
    bev, lab = load_frame(fr)
    if not (bev > 0).any():
        return None
    result = run_frame(bev, lab, gt, lambda b: candidate_mask(b, PANDAR128_GRID, config),
                       FitConfig(), CorridorConfig())
    # summarize só usa estas estatísticas; não preservar 1 MB de máscara por quadro.
    return {k: result[k] for k in ("cell", "iam", "cor", "t_mask_ms", "t_fit_ms")}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def grid(**kwargs):
    return [replace(CandidateConfig(), **dict(zip(kwargs, vals)))
            for vals in itertools.product(*kwargs.values())]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--phase", choices=("diagnostico", "all", "grades"), default="all")
    ap.add_argument("--grades", type=Path, default=None,
                    help="JSON com as listas de valores de cada variante (padrão: as grades de 27/10)")
    ap.add_argument("--out", type=Path, default=WS / "results/lanes/sensibilidade_classico_20261027")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    prov = provenance(WS, CODE)
    manifest = {}
    selections = {}
    for split, every in (("train", 3), ("validation", 1)):
        selections[split] = frames_with_data([split], every)
        entries = []
        for fr, _ in selections[split]:
            entries.append({"trace": fr.trace, "k": fr.k,
                            "input_sha256": digest(fr.input_path), "target_sha256": digest(fr.target_path)})
        manifest[split] = {"every": every, "frames": entries}
    # As anotações vetoriais também fazem parte da identidade das entradas.
    root = WS / "data/public/pandar128"
    polys = sorted({root / fr.split / fr.trace / (fr.trace + "_polyline_annotation_list.npz")
                    for frames in selections.values() for fr, _ in frames})
    manifest["polylines"] = {str(p.relative_to(WS)): digest(p) for p in polys}
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest_path = a.out / "entradas.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("As entradas mudaram; use outra pasta de saída.")
    atomic_json(manifest_path, manifest)
    path = a.out / "resultados.json"
    state = {"procedencia": prov, "entradas_sha256": manifest_hash, "test_usado": False,
             "selecao": "maior IAM-F1 no treino; validação do melhor de cada grade",
             "results": [], "grades": {}}
    if path.exists():
        state = json.loads(path.read_text())
        if state["procedencia"]["codigo_sha256"] != prov["codigo_sha256"]:
            raise ValueError("O código mudou; use outra pasta de saída.")
        if state["entradas_sha256"] != manifest_hash:
            raise ValueError("O manifesto mudou; use outra pasta de saída.")
    def evaluate(config, split, pool):
        cfg = asdict(config)
        cfg = json.loads(json.dumps(cfg))  # tuplas como listas também na retomada
        existing = next((r for r in state["results"] if r["split"] == split and r["config"] == cfg), None)
        if existing is not None:
            return existing
        start = time.monotonic()
        tasks = ((fr, gt, config) for fr, gt in selections[split])
        rows = [r for r in pool.map(evaluate_frame, tasks, chunksize=4) if r is not None]
        sm = summarize(rows)
        row = {"split": split, "config": cfg, "frames": sm["frames"],
               "iam_f1": sm["iam_f1"], "cell_f1": sm["cell_f1"],
               "sucesso_10m": sm["corridor"]["10m"]["center"]["sucesso_conjunto"],
               "segundos": time.monotonic() - start}
        state["results"].append(row)
        atomic_json(path, state)
        print(json.dumps(row), flush=True)
        return row
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if a.phase in ("diagnostico", "all"):
            diagnostic = grid(t_min=[.45], k_mad=[2.], c_min=[.2], ratio_min=[1.4, 0.])
            for cfg in diagnostic:
                evaluate(cfg, "train", pool)
                evaluate(cfg, "validation", pool)
        if a.phase in ("all", "grades"):
            if a.grades is not None:
                spec = json.loads(a.grades.read_text())
                grids = {name: grid(**axes) for name, axes in spec.items()}
                state["grades_especificacao"] = spec
            else:
                grids = {
                    "absoluta": grid(t_min=[.4,.45,.5], k_mad=[1.,1.5,2.,3.], c_min=[.1,.2,.25,.3], ratio_min=[0.]),
                    "razao": grid(k_mad=[.5,1.,1.5,2.], ratio_min=[1.1,1.2,1.3,1.4,1.7], t_min=[.05], c_min=[0.]),
                }
            for name, configs in grids.items():
                results = [evaluate(cfg, "train", pool) for cfg in configs]
                best = max(results, key=lambda r: (r["iam_f1"], r["sucesso_10m"]))
                validation = evaluate(CandidateConfig(**best["config"]), "validation", pool)
                state["grades"][name] = {"combinacoes": len(configs), "melhor_treino": best,
                                         "validacao": validation}
                atomic_json(path, state)
        state["fase_concluida"] = a.phase
        atomic_json(path, state)
    print(path, flush=True)


if __name__ == "__main__":
    main()
