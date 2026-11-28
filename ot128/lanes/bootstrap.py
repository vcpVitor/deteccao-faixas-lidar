"""Bootstrap pareado das métricas do estudo 1: todos os métodos são reamostrados nos mesmos quadros.

Dois esquemas: por grupo (sorteia trajetos inteiros com reposição; conservador, mas com poucos trajetos o
intervalo é grosseiro) e por blocos (dentro de cada trajeto, blocos de quadros consecutivos, o que preserva a
correlação temporal de curto prazo). Intervalos percentis.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def f1_from_counts(tp, fp, fn) -> float:
    """F1 micro (contagens somadas sobre os quadros); NaN se não há positivo previsto nem anotado."""
    tp, fp, fn = float(np.sum(tp)), float(np.sum(fp)), float(np.sum(fn))
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else float("nan")


def joint_success(gt_l, gt_r, err_l, err_r, tol: float = 0.20) -> float:
    """Entre os quadros com os dois limites anotados, fração com os dois a até `tol` (sem previsão = falha)."""
    both = np.asarray(gt_l, bool) & np.asarray(gt_r, bool)
    if not both.any():
        return float("nan")
    ok = (np.nan_to_num(err_l, nan=np.inf) <= tol) & (np.nan_to_num(err_r, nan=np.inf) <= tol)
    return float((ok & both).sum() / both.sum())


def resample(groups: np.ndarray, rng: np.random.Generator, scheme: str = "grupo", block: int = 5) -> np.ndarray:
    """Índices de uma réplica. "grupo": grupos inteiros com reposição; "blocos": em cada grupo, blocos móveis de
    `block` quadros consecutivos até completar o tamanho do grupo (os quadros de cada grupo em ordem temporal)."""
    uniq = np.unique(groups)
    if scheme == "grupo":
        return np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(uniq, size=len(uniq))])
    if scheme != "blocos":
        raise ValueError(scheme)
    out = []
    for g in uniq:
        idx = np.flatnonzero(groups == g)
        b = min(block, len(idx))
        starts = rng.integers(0, len(idx) - b + 1, size=-(-len(idx) // b))
        out.append(np.concatenate([idx[s:s + b] for s in starts])[:len(idx)])
    return np.concatenate(out)


def bootstrap_ci(stat: Callable[[np.ndarray], np.ndarray], groups: np.ndarray, n_boot: int = 5000,
                 scheme: str = "grupo", block: int = 5, seed: int = 0, level: float = 0.95):
    """(valor pontual, limite inferior, limite superior) de um vetor de estatísticas `stat(índices)`."""
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    point = np.asarray(stat(np.arange(len(groups))), float)
    reps = np.array([stat(resample(groups, rng, scheme, block)) for _ in range(n_boot)], float)
    a = 100 * (1 - level) / 2
    lo, hi = np.nanpercentile(reps, [a, 100 - a], axis=0)
    return point, lo, hi
