"""Offset lateral e concordância entre séries no tempo (estudo 2: LiDAR × sistema de faixa de série do carro).

Convenção do offset: distância lateral do ponto de referência do veículo (x à frente da origem do LiDAR) até o
centro da faixa, positiva quando o veículo está à **esquerda** do centro (o centro fica à direita, y < 0). Se o
sistema do carro usar o sinal contrário, troca-se `sinal` (ou o sinal da câmera no comparador).

A câmera do carro também estima o offset: a comparação é de **concordância** entre dois sistemas, não de erro
contra a verdade. Uma referência independente (ex.: trena nas paradas) é tratada à parte.
"""
from __future__ import annotations

import numpy as np

from .geometry import Corridor


def lateral_offset(cor: Corridor, x: float, sinal: float = 1.0) -> float:
    """Offset lateral em x (m à frente da origem do LiDAR); NaN se o corredor não cobre x dos dois lados."""
    c = float(cor.center_at(np.array([x]))[0])
    return float("nan") if np.isnan(c) else sinal * (-c)


def estimate_lag(t_ref, y_ref, t_out, y_out, max_lag: float = 2.0, passo: float = 0.01,
                 min_pares: int = 30) -> tuple[float, float, int]:
    """Atraso (s) a somar aos instantes de `t_out` para melhor casar com a série de referência: maximiza a
    correlação das séries sem média. Devolve (atraso, correlação, pares usados)."""
    t_ref, y_ref = np.asarray(t_ref, float), np.asarray(y_ref, float)
    t_out, y_out = np.asarray(t_out, float), np.asarray(y_out, float)
    ok = np.isfinite(t_out) & np.isfinite(y_out)
    t_out, y_out = t_out[ok], y_out[ok]
    melhor = (0.0, -np.inf, 0)
    for lag in np.arange(-max_lag, max_lag + passo / 2, passo):
        b = np.interp(t_ref, t_out + lag, y_out, left=np.nan, right=np.nan)
        m = np.isfinite(y_ref) & np.isfinite(b)
        if m.sum() < min_pares:
            continue
        a, c = y_ref[m] - y_ref[m].mean(), b[m] - b[m].mean()
        den = np.sqrt((a * a).sum() * (c * c).sum())
        r = float((a * c).sum() / den) if den > 0 else -np.inf
        if r > melhor[1]:
            melhor = (float(lag), r, int(m.sum()))
    return melhor


def agreement(a, b) -> dict:
    """Concordância entre duas medidas do mesmo instante (Bland–Altman): viés, desvio, limites de 95 %."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    d = a[m] - b[m]
    if d.size < 2:
        return {"n": int(d.size)}
    vies, dp = float(d.mean()), float(d.std(ddof=1))
    return {"n": int(d.size), "vies_m": vies, "dp_m": dp, "rmse_m": float(np.sqrt((d * d).mean())),
            "limite_inferior_m": vies - 1.96 * dp, "limite_superior_m": vies + 1.96 * dp,
            "ate_0.10m": float((np.abs(d) <= 0.10).mean()), "ate_0.20m": float((np.abs(d) <= 0.20).mean())}


def interp_gaps(t, t_src, y_src, max_gap: float | None = None) -> np.ndarray:
    """Interpola (t_src, y_src) nos instantes t; NaN fora do intervalo e, com `max_gap`, onde as duas amostras
    válidas vizinhas distam mais que isso (s): a câmera sem faixa por 2 s não vira uma rampa inventada."""
    t = np.asarray(t, float)
    t_src, y_src = np.asarray(t_src, float), np.asarray(y_src, float)
    ok = np.isfinite(t_src) & np.isfinite(y_src)
    t_src, y_src = t_src[ok], y_src[ok]
    o = np.argsort(t_src)
    t_src, y_src = t_src[o], y_src[o]
    if t_src.size < 2:
        return np.full(t.shape, np.nan)
    y = np.interp(t, t_src, y_src, left=np.nan, right=np.nan)
    if max_gap:
        j = np.clip(np.searchsorted(t_src, t), 1, t_src.size - 1)
        y[(t_src[j] - t_src[j - 1]) > max_gap] = np.nan
    return y


def bin_mean(t, y, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Média de y em intervalos de dt (s): (centros dos intervalos com amostras, médias). Reduz o IMU (~100 Hz,
    ruidoso) a uma série regular antes da correlação com o yaw rate do carro."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    if not t.size:
        return np.zeros(0), np.zeros(0)
    k = np.floor((t - t.min()) / dt).astype(np.int64)
    n = np.bincount(k)
    s = np.bincount(k, weights=y)
    has = n > 0
    return t.min() + (np.flatnonzero(has) + 0.5) * dt, s[has] / n[has]
