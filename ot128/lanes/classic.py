"""Referência clássica: candidatos de pintura no BEV de refletividade.

A pintura costuma refletir mais que o pavimento a 905 nm, mas o nível absoluto cai com a distância e o ângulo de
incidência e muda com o material e a chuva (no Pandar128, pintura molhada fica em ~0,1, contra ~0,6 no seco).
Por isso o limiar é relativo: ao pavimento de cada faixa de distância (mediana e MAD das células com retorno) e à
vizinhança local (razão sobre a média de fundo numa janela métrica), o que também o torna independente da escala
radiométrica do sensor. Valores na unidade do BEV do Pandar128: refletividade/255 (ver bev.reflectivity_unit).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

from .bev import BevGrid


@dataclass(frozen=True)
class CandidateConfig:
    """Padrões = variante por RAZÃO, da busca em grade no TREINO do Pandar128 (15/10, results/lanes/
    pandar128_classic_train/tuning_razao.json). Entre ela e a variante ABSOLUTA (tuning_absoluto.json), a
    escolha foi feita só na VALIDAÇÃO (20/10, results/lanes/selecao_validacao/decisao.json): venceu a absoluta,
    hoje o método tradicional principal (CLASSICO_ABSOLUTO, abaixo). A bancada usa outra escala
    (scripts/lane_bench.py)."""
    band_m: float = 2.0                        # faixas de distância (em x) para estimar o pavimento
    k_mad: float = 1.5                         # limiar da faixa = mediana + k·1,4826·MAD
    t_min: float = 0.05                        # piso absoluto do limiar (~13/255: ruído)
    local_m: tuple[float, float] = (1.0, 2.0)  # janela (x, y) da média local de fundo, em metros
    c_min: float = 0.0                         # contraste mínimo (diferença) sobre a média local
    ratio_min: float = 1.4                     # razão mínima sobre a média local (0 = desligado)
    min_band_cells: int = 30                   # faixa com menos células com retorno não gera candidatos


def band_thresholds(bev: np.ndarray, grid: BevGrid, cfg: CandidateConfig,
                    support: np.ndarray | None = None) -> np.ndarray:
    """Limiar por coluna (NaN onde a faixa de distância tem poucas células com retorno)."""
    support = bev > 0 if support is None else support
    cols = bev.shape[1]
    x_cols, _ = grid.to_metric(np.zeros(cols), np.arange(cols))
    band = np.floor((x_cols - grid.x_min) / cfg.band_m).astype(int)
    thr = np.full(cols, np.nan)
    for b in np.unique(band):
        cs = band == b
        v = bev[:, cs][support[:, cs]]
        if v.size < cfg.min_band_cells:
            continue
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        thr[cs] = max(cfg.t_min, med + cfg.k_mad * 1.4826 * mad)
    return thr


def local_background(bev: np.ndarray, grid: BevGrid, cfg: CandidateConfig,
                     support: np.ndarray | None = None) -> np.ndarray:
    """Média dos valores com retorno numa janela métrica em torno de cada célula (0 onde não há retorno)."""
    support = bev > 0 if support is None else support
    size = (max(1, round(cfg.local_m[1] / grid.cell)), max(1, round(cfg.local_m[0] / grid.cell)))
    s = uniform_filter(np.where(support, bev, 0).astype(np.float64), size=size, mode="constant")
    n = uniform_filter(support.astype(np.float64), size=size, mode="constant")
    return np.divide(s, n, out=np.zeros_like(s), where=n > 1e-9)


def candidate_mask(bev: np.ndarray, grid: BevGrid, cfg: CandidateConfig = CandidateConfig(),
                   support: np.ndarray | None = None) -> np.ndarray:
    """Células candidatas a pintura: acima do limiar da faixa de distância e com contraste local."""
    support = bev > 0 if support is None else support
    thr = band_thresholds(bev, grid, cfg, support)
    above = bev >= np.where(np.isnan(thr), np.inf, thr)[None, :]
    bg = local_background(bev, grid, cfg, support)
    return support & above & (bev - bg >= cfg.c_min) & (bev >= cfg.ratio_min * bg)


# Variantes nomeadas do estudo 1 (escolha na validação em 20/10/2026, results/lanes/selecao_validacao/decisao.json):
# o ABSOLUTO venceu pelo IAM-F1 e é o método tradicional principal; a RAZÃO (padrão de CandidateConfig) fica como
# variante secundária, por não depender da escala de refletividade do sensor.
CLASSICO_ABSOLUTO = CandidateConfig(k_mad=2.0, t_min=0.45, c_min=0.20, ratio_min=0.0)
CLASSICO_RAZAO = CandidateConfig()
CLASSICOS = {"absoluto": CLASSICO_ABSOLUTO, "razao": CLASSICO_RAZAO}
