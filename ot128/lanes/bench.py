"""Ensaio de bancada: OT128 parado sobre a mesa observando amostras de pintura/fita no piso à frente.

Com o sensor parado, várias voltas podem ser acumuladas sem compensação de movimento. O piso é ajustado só com
pontos bem abaixo do sensor (a mesa e os objetos sobre ela formam planos maiores perto da origem), e as amostras
são achadas pela diferença para uma gravação do piso vazio, célula a célula: não é preciso medir onde cada uma
foi colocada. Medidas por amostra: refletividade (byte original) na amostra e no mesmo trecho de piso vazio,
pontos por volta e distância — o que decide se o contraste e a cobertura bastam.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .bev import BevGrid, RoadFrame, rasterize
from .classic import CandidateConfig, candidate_mask
from .geometry import Corridor, CorridorConfig, FitConfig, LaneLine, fit_lines, mask_points, select_corridor

BENCH_GRID = BevGrid.padded_to((1.5, 6.62), (-2.56, 2.56), 0.02)   # 256 × 256 células de 2 cm

# Escala de bancada: fita de 2–10 cm a 2–6 m do sensor, piso escuro (bytes ~2–10 nas gravações de 14/10).
# Valores iniciais, não ajustados com fita real: a gravação da bancada é que vai calibrá-los.
BENCH_CANDIDATES = CandidateConfig(band_m=0.5, k_mad=5.0, t_min=0.06, local_m=(0.3, 0.5), c_min=0.03,
                                   ratio_min=2.0, min_band_cells=20)
BENCH_FIT = FitConfig(reach_x=0.4, reach_y=0.05, min_cells=8, min_length=0.3, max_slope=1.0, max_spread=0.05,
                      ransac_tol=0.03, deg2_min_length=1.5, merge_gap=1.0, merge_tol=0.08, fill_tol=0.04,
                      fill_bin=0.1)
BENCH_CORRIDOR = CorridorConfig(x_ref=2.5, max_lead=2.0, width_range=(0.2, 2.0), y_max=1.5)


def fit_floor(xyz: np.ndarray, z_max: float = -0.5, thresh: float = 0.03, iters: int = 1500,
              max_tilt_deg: float = 8.0, seed: int = 0, r_range: tuple[float, float] | None = None,
              max_points: int = 80_000) -> tuple[np.ndarray, float, np.ndarray]:
    """Plano do piso (normal para cima, d = altura do sensor) por RANSAC só com pontos de z < z_max (e, se dado,
    com distância horizontal em `r_range`, ex.: para não pegar o teto do carro). Retorna (normal, d, inliers)."""
    sel = xyz[:, 2] < z_max
    if r_range is not None:
        r = np.hypot(xyz[:, 0], xyz[:, 1])
        sel &= (r >= r_range[0]) & (r <= r_range[1])
    cand_idx = np.flatnonzero(sel)
    if cand_idx.size < 100:
        raise ValueError(f"poucos pontos abaixo de z = {z_max} m: o piso não aparece")
    rng = np.random.default_rng(seed)
    sub = cand_idx if cand_idx.size <= max_points else rng.choice(cand_idx, max_points, replace=False)
    P = xyz[sub]
    cos_tilt = np.cos(np.deg2rad(max_tilt_deg))
    best_n, best_d, best_c = None, 0.0, -1
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if abs(n[2]) < cos_tilt:
            continue
        if n[2] < 0:
            n = -n
        d = -float(n @ s[0])
        c = int((np.abs(P @ n + d) < thresh).sum())
        if c > best_c:
            best_n, best_d, best_c = n, d, c
    if best_n is None:
        raise ValueError("nenhum plano aproximadamente horizontal abaixo do sensor")
    inl = np.abs(P @ best_n + best_d) < thresh
    Q = P[inl]
    cen = Q.mean(axis=0)
    n = np.linalg.svd(Q - cen, full_matrices=False)[2][-1]
    n = n if n[2] > 0 else -n
    d = -float(n @ cen)
    return n, d, np.abs(xyz @ n + d) < thresh


@dataclass
class FloorBev:
    """BEV do piso acumulado em várias voltas (refletividade em bytes originais)."""
    grid: BevGrid
    count: np.ndarray        # pontos por célula, somados nas voltas
    mean: np.ndarray         # refletividade média (bytes)
    vmax: np.ndarray         # refletividade máxima (bytes)
    revolutions: int


def floor_bev(xyz_sensor: np.ndarray, refl: np.ndarray, frame: RoadFrame, revolutions: int,
              grid: BevGrid = BENCH_GRID, z_tol: float = 0.04) -> FloorBev:
    p = frame.apply(xyz_sensor)
    on = np.abs(p[:, 2]) < z_tol
    x, y, v = p[on, 0], p[on, 1], np.asarray(refl, dtype=np.float64)[on]
    return FloorBev(grid, rasterize(grid, x, y, reduce="count"), rasterize(grid, x, y, v, "mean"),
                    rasterize(grid, x, y, v, "max"), revolutions)


def distance_table(fb: FloorBev, edges=(1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.62)) -> list[dict]:
    """Piso visível e sua refletividade por faixa de distância à frente (x)."""
    g = fb.grid
    x_cols, _ = g.to_metric(np.zeros(g.shape[1]), np.arange(g.shape[1]))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        cs = (x_cols >= a) & (x_cols < b)
        seen = fb.count[:, cs] > 0
        v = fb.mean[:, cs][seen]
        rows.append({"x_m": [a, b], "visible_m2": float(seen.sum() * g.cell ** 2),
                     "points_per_rev_per_m2": float(fb.count[:, cs].sum() / fb.revolutions / max(seen.sum(), 1)
                                                    / g.cell ** 2),
                     "refl_p10_p50_p90": np.percentile(v, [10, 50, 90]).round(1).tolist() if v.size else None})
    return rows


@dataclass
class Blob:
    label: int
    x_m: tuple[float, float]
    y_m: tuple[float, float]
    area_m2: float
    cells: int
    refl_sample_p50: float          # bytes, média por célula na gravação com a amostra
    refl_floor_p50: float           # bytes, mesmas células na gravação do piso vazio
    ratio: float                    # amostra / piso (p50)
    points_per_rev: float


def find_samples(with_s: FloorBev, empty: FloorBev, min_delta: float = 6.0, min_cells: int = 6) -> list[Blob]:
    """Regiões em que a refletividade subiu em relação ao piso vazio (células vistas nas duas gravações)."""
    both = (with_s.count > 0) & (empty.count > 0)
    delta = np.where(both, with_s.mean - empty.mean, 0.0)
    floor_v = empty.mean[empty.count > 0]
    mad = float(np.median(np.abs(floor_v - np.median(floor_v)))) if floor_v.size else 0.0
    thr = max(min_delta, 5 * 1.4826 * mad)
    lab, n = ndimage.label(delta > thr, structure=np.ones((3, 3)))
    g = with_s.grid
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < min_cells:
            continue
        r, c = np.nonzero(m)
        x, y = g.to_metric(r, c)
        s, f = with_s.mean[m], empty.mean[m]
        out.append(Blob(i, (float(x.min()), float(x.max())), (float(y.min()), float(y.max())),
                        float(m.sum() * g.cell ** 2), int(m.sum()), float(np.median(s)), float(np.median(f)),
                        float(np.median(s) / max(np.median(f), 0.5)),
                        float(with_s.count[m].sum() / with_s.revolutions)))
    return sorted(out, key=lambda b: (b.x_m[0], b.y_m[0]))


def bench_lines(fb: FloorBev) -> tuple[np.ndarray, list[LaneLine], Corridor]:
    """Detector clássico na escala de bancada sobre o BEV acumulado do piso: (candidatas, linhas, corredor)."""
    support = fb.count > 0
    unit = np.where(support, fb.mean / 255.0, 0.0).astype(np.float32)
    cand = candidate_mask(unit, fb.grid, BENCH_CANDIDATES, support=support)
    lines = fit_lines(*mask_points(cand, fb.grid), BENCH_FIT, support=mask_points(support, fb.grid))
    return cand, lines, select_corridor(lines, BENCH_CORRIDOR)
