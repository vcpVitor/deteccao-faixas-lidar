#!/usr/bin/env python3
"""Incerteza do estudo 1: IC95 por bootstrap pareado das métricas e das diferenças entre os métodos.

Lê frames.csv de cada execução de scripts/lane_eval_pandar128.py (versão com as colunas do corredor por estação)
e reamostra os mesmos quadros para todos os métodos, em dois esquemas (ot128.lanes.bootstrap): por trajeto
(conservador; só 6 trajetos de teste) e por blocos de --bloco quadros consecutivos dentro de cada trajeto.
Separa também os trajetos de teste pela sessão de gravação: vista no treino da rede, vista só na validação ou
inédita (com um trajeto por grupo, o IC por blocos mede só a variação dentro daquele trajeto).

Saída: <dir>/incerteza.json e uma tabela no terminal.

Uso:
  .venv/bin/python scripts/lane_bootstrap.py --dir results/lanes/estudo1_reproducao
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

from ot128.lanes.bootstrap import bootstrap_ci, f1_from_counts, joint_success  # noqa: E402
from ot128.provenance import provenance  # noqa: E402

RUNS = ("classico_absoluto", "classico_razao", "rede")
PARES = (("rede", "classico_absoluto"), ("rede", "classico_razao"), ("classico_razao", "classico_absoluto"))
TOL_M = 0.20


def sessao(trace: str) -> str:
    """Veh01_20230208_105703_008 -> Veh01_20230208_105703 (a sessão de gravação)."""
    return trace.rsplit("_", 1)[0]


def carrega(path: Path) -> dict:
    rows = sorted(csv.DictReader(open(path, newline="")), key=lambda r: (r["trace"], int(r["k"])))

    def col(nome, tipo=float):
        return np.array([tipo(r[nome]) if r[nome] not in ("", "nan") else np.nan for r in rows])

    if "err_left_10m" not in rows[0]:
        sys.exit(f"{path}: frames.csv sem as colunas do corredor por estação (rode o avaliador atual)")
    return {"chave": [(r["trace"], int(r["k"])) for r in rows], "trace": np.array([r["trace"] for r in rows]),
            **{c: col(c) for c in ("iam_tp", "iam_fp", "iam_fn", "cell_tp", "cell_fp", "cell_fn",
                                   "err_left_10m", "err_right_10m", "err_center_10m")},
            "gt_left_10m": col("gt_left_10m") > 0, "gt_right_10m": col("gt_right_10m") > 0}


def metricas(d: dict, idx: np.ndarray) -> list[float]:
    """IAM-F1, F1 por célula, sucesso conjunto a 10 m e erro p50 do centro a 10 m, nos quadros `idx`."""
    both = d["gt_left_10m"][idx] & d["gt_right_10m"][idx]
    ce = d["err_center_10m"][idx][both]
    ce = ce[np.isfinite(ce)]
    return [f1_from_counts(d["iam_tp"][idx], d["iam_fp"][idx], d["iam_fn"][idx]),
            f1_from_counts(d["cell_tp"][idx], d["cell_fp"][idx], d["cell_fn"][idx]),
            joint_success(d["gt_left_10m"][idx], d["gt_right_10m"][idx], d["err_left_10m"][idx],
                          d["err_right_10m"][idx], TOL_M),
            float(np.median(ce)) if ce.size else float("nan")]


NOMES = ("iam_f1", "cell_f1", "sucesso_10m", "erro_centro_p50_10m")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/lanes/estudo1_reproducao")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--bloco", type=int, default=5, help="quadros consecutivos por bloco (esquema por blocos)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    base = Path(a.dir) if Path(a.dir).is_absolute() else WS / a.dir

    runs = {f"{r}{s}": carrega(base / f"{r}{s}" / "frames.csv") for r in RUNS for s in ("", "_ext8m")}
    chave = runs["rede"]["chave"]
    for nome, d in runs.items():
        if d["chave"] != chave:
            sys.exit(f"{nome}: quadros diferentes dos da rede; o bootstrap pareado exige os mesmos quadros")
    traces = runs["rede"]["trace"]
    info = json.load(open(base / "rede" / "summary.json"))["config"]["train_info"]
    treino = {sessao(t) for t in info["train_traces"]}
    nomes_runs = list(runs)

    def stat(idx):
        v = {n: metricas(runs[n], idx) for n in nomes_runs}
        out = [x for n in nomes_runs for x in v[n]]
        for s in ("", "_ext8m"):
            out += [v[f"{p}{s}"][j] - v[f"{q}{s}"][j] for p, q in PARES for j in range(len(NOMES))]
        return np.array(out)

    rotulos = [(n, m) for n in nomes_runs for m in NOMES]
    rotulos += [(f"{p}{s}_menos_{q}{s}", m) for s in ("", "_ext8m") for p, q in PARES for m in NOMES]
    res = {"date": str(date.today()), "dir": str(base.relative_to(WS)) if base.is_relative_to(WS) else str(base),
           "procedencia": provenance(WS, ("ot128/lanes/*.py", "scripts/lane_bootstrap.py")),
           "quadros": len(chave), "trajetos": sorted(set(traces)), "n_boot": a.n_boot, "seed": a.seed,
           "tolerancia_m": TOL_M, "nivel": 0.95,
           "esquemas": {"trajeto": "sorteia os trajetos de teste com reposição (6 trajetos: intervalo grosseiro)",
                        "blocos": f"blocos móveis de {a.bloco} quadros consecutivos dentro de cada trajeto"},
           "metodos": {}, "diferencas": {}, "por_sessao": {}}
    for esquema, sch in (("trajeto", "grupo"), ("blocos", "blocos")):
        p, lo, hi = bootstrap_ci(stat, traces, a.n_boot, sch, a.bloco, a.seed)
        for i, (n, m) in enumerate(rotulos):
            alvo = res["diferencas"] if "_menos_" in n else res["metodos"]
            alvo.setdefault(n, {}).setdefault(m, {"valor": float(p[i])})[f"ic95_{esquema}"] = [float(lo[i]), float(hi[i])]

    validacao = {sessao(t) for t in info["val_traces"]}
    grupo_de = np.array(["sessao_no_treino" if sessao(t) in treino else
                         "sessao_so_na_validacao" if sessao(t) in validacao else "sessao_inedita" for t in traces])
    for grupo in ("sessao_no_treino", "sessao_so_na_validacao", "sessao_inedita"):
        idx = np.flatnonzero(grupo_de == grupo)
        if not idx.size:
            continue
        sub = {n: {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx]) for k, v in d.items()}
               for n, d in runs.items()}

        def stat_g(j, sub=sub):
            return np.array([x for n in ("classico_absoluto", "classico_razao", "rede")
                             for x in metricas(sub[n], j)[:1]] +
                            [metricas(sub["rede"], j)[0] - metricas(sub["classico_absoluto"], j)[0]])

        p, lo, hi = bootstrap_ci(stat_g, traces[idx], a.n_boot, "blocos", a.bloco, a.seed)
        res["por_sessao"][grupo] = {
            "trajetos": sorted(set(traces[idx])), "quadros": int(idx.size),
            **{f"iam_f1_{n}": {"valor": float(p[i]), "ic95_blocos": [float(lo[i]), float(hi[i])]}
               for i, n in enumerate(("classico_absoluto", "classico_razao", "rede"))},
            "iam_f1_rede_menos_absoluto": {"valor": float(p[3]), "ic95_blocos": [float(lo[3]), float(hi[3])]}}
    json.dump(res, open(base / "incerteza.json", "w"), indent=1, ensure_ascii=False)

    def fmt(e, m):
        return (f"{e['valor']:+.3f}" if m != "erro_centro_p50_10m" else f"{e['valor']:+.3f} m") + \
            f"  trajeto [{e['ic95_trajeto'][0]:+.3f}; {e['ic95_trajeto'][1]:+.3f}]" + \
            f"  blocos [{e['ic95_blocos'][0]:+.3f}; {e['ic95_blocos'][1]:+.3f}]"

    for titulo, bloco in (("métodos", res["metodos"]), ("diferenças (pareadas)", res["diferencas"])):
        print(f"== {titulo}")
        for n, ms in bloco.items():
            for m, e in ms.items():
                if m in ("iam_f1", "sucesso_10m"):
                    print(f"  {n:44s} {m:12s} {fmt(e, m)}")
    for g, e in res["por_sessao"].items():
        r = e["iam_f1_rede_menos_absoluto"]
        print(f"== {g}: {len(e['trajetos'])} trajeto(s), {e['quadros']} quadros; IAM-F1 rede {e['iam_f1_rede']['valor']:.3f}, "
              f"absoluto {e['iam_f1_classico_absoluto']['valor']:.3f}, razão {e['iam_f1_classico_razao']['valor']:.3f}; "
              f"rede − absoluto {r['valor']:+.3f} [{r['ic95_blocos'][0]:+.3f}; {r['ic95_blocos'][1]:+.3f}]")
    print(f"saída: {base / 'incerteza.json'}")


if __name__ == "__main__":
    main()
