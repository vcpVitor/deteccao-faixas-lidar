"""Métricas de faixas: por célula, por polilinha (IAM-F1) e do corredor.

Acurácia de pixels não é usada: com pintura em ~0,1–1 % das células, ela fica perto de 100 % mesmo sem detectar
nada. O IAM-F1 segue o paper do Pandar128 (tolerância lateral de 0,2 m na mesma posição longitudinal), mas aqui as
duas polilinhas são reamostradas no mesmo passo em x, para que verdadeiros e falsos positivos sejam contados na
mesma densidade; por isso o número não é idêntico ao da tabela do paper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation

from .geometry import Corridor


def prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if tp and (p + r) else (0.0 if tp + fp + fn else float("nan"))
    return p, r, f


def cell_counts(pred: np.ndarray, label: np.ndarray, valid: np.ndarray | None = None,
                tol_cells: int = 0) -> tuple[int, int, int]:
    """(TP, FP, FN) por célula. Com tolerância, uma célula prevista conta como certa se houver rótulo a até
    `tol_cells` células, e uma rotulada conta como encontrada se houver previsão a essa distância."""
    pred = pred.astype(bool)
    label = label.astype(bool)
    if valid is not None:
        pred, label = pred & valid, label & valid
    if tol_cells > 0:
        st = np.ones((2 * tol_cells + 1,) * 2, bool)
        tp_pred = int((pred & binary_dilation(label, st)).sum())
        tp_label = int((label & binary_dilation(pred, st)).sum())
        return tp_label, int(pred.sum()) - tp_pred, int(label.sum()) - tp_label
    tp = int((pred & label).sum())
    return tp, int(pred.sum()) - tp, int(label.sum()) - tp


def resample_by_x(xy: np.ndarray, step: float, x_range: tuple[float, float] | None = None) -> np.ndarray:
    """Polilinha y(x) amostrada em múltiplos de `step` dentro do seu domínio (e de `x_range`)."""
    xy = np.asarray(xy, dtype=np.float64)
    order = np.argsort(xy[:, 0], kind="stable")
    x, idx = np.unique(xy[order, 0], return_index=True)
    y = xy[order, 1][idx]
    lo, hi = x[0], x[-1]
    if x_range is not None:
        lo, hi = max(lo, x_range[0]), min(hi, x_range[1])
    if hi < lo:
        return np.zeros((0, 2))
    xs = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
    return np.column_stack([xs, np.interp(xs, x, y)])


def _matched(points: np.ndarray, others: list[np.ndarray], tau: float) -> np.ndarray:
    ok = np.zeros(len(points), bool)
    for o in others:
        if len(o) < 2:
            continue
        inside = (points[:, 0] >= o[0, 0]) & (points[:, 0] <= o[-1, 0])
        ok |= inside & (np.abs(np.interp(points[:, 0], o[:, 0], o[:, 1]) - points[:, 1]) < tau)
    return ok


def iam_counts(pred: list[np.ndarray], gt: list[np.ndarray], tau: float = 0.2, step: float = 0.1,
               x_range: tuple[float, float] | None = None) -> tuple[int, int, int]:
    """(TP, FP, FN) do IAM-F1: pontos da anotação com uma previsão a menos de `tau` na mesma posição x (TP/FN) e
    pontos previstos sem anotação a menos de `tau` (FP)."""
    g = [r for p in gt if len(p) >= 2 and len(r := resample_by_x(p, step, x_range)) >= 1]
    q = [r for p in pred if len(p) >= 2 and len(r := resample_by_x(p, step, x_range)) >= 1]
    gp = np.concatenate(g) if g else np.zeros((0, 2))
    qp = np.concatenate(q) if q else np.zeros((0, 2))
    tp = int(_matched(gp, q, tau).sum())
    fp = int((~_matched(qp, g, tau)).sum())
    return tp, fp, len(gp) - tp


@dataclass
class CorridorErrors:
    stations: np.ndarray
    left: np.ndarray            # |erro| do limite esquerdo em cada estação (NaN se faltar previsão ou anotação)
    right: np.ndarray
    center: np.ndarray
    gt_left: np.ndarray         # anotação tem o limite nessa estação?
    gt_right: np.ndarray
    pred_left: np.ndarray       # previsão tem o limite nessa estação?
    pred_right: np.ndarray


def corridor_errors(pred: Corridor, gt: Corridor, stations=(5.0, 10.0, 15.0, 20.0, 30.0)) -> CorridorErrors:
    s = np.asarray(stations, dtype=np.float64)
    pl, pr = pred.bounds_at(s)
    gl, gr = gt.bounds_at(s)
    return CorridorErrors(s, np.abs(pl - gl), np.abs(pr - gr), np.abs(0.5 * (pl + pr) - 0.5 * (gl + gr)),
                          ~np.isnan(gl), ~np.isnan(gr), ~np.isnan(pl), ~np.isnan(pr))
