"""Geometria das marcações: agrupamento, ajuste de curvas e seleção do corredor.

Recebe pontos (x, y) no referencial da via (x à frente, y à esquerda) das células marcadas como pintura, venham do
limiar clássico ou de uma rede. Como no SimpleLidarLane, o agrupamento é anisotrópico (alcance longitudinal grande,
lateral pequeno); aqui o ajuste é polinomial robusto (grau ≤ 2) para representar curvas, e segmentos colineares
de linhas tracejadas são unidos. A saída do corredor diz se cada limite foi observado; nada é inventado.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import DBSCAN

from .bev import BevGrid


@dataclass(frozen=True)
class FitConfig:
    reach_x: float = 3.0          # alcance longitudinal do agrupamento (m)
    reach_y: float = 0.25         # alcance lateral do agrupamento (m)
    min_samples: int = 3
    min_cells: int = 8
    min_length: float = 1.5       # extensão mínima em x de um segmento (m)
    max_slope: float = 0.6        # |dy/dx| máximo (~31°): descarta estruturas transversais
    max_spread: float = 0.25      # desvio lateral RMS máximo em torno da curva (m)
    ransac_tol: float = 0.12      # m
    ransac_iters: int = 300
    max_lines_per_cluster: int = 4
    deg2_min_length: float = 12.0  # abaixo disso, reta
    merge_gap: float = 20.0       # vão máximo (m) entre segmentos de uma mesma linha tracejada
    merge_tol: float = 0.30       # desvio lateral (m) aceito na extrapolação, + 1 cm por metro de vão
    min_fill: float = 0.3         # mín. de candidatas entre retornos junto à curva (escolhido na validação, 15/10)
    fill_tol: float = 0.10        # meia largura (m) da faixa em torno da curva usada no preenchimento
    fill_bin: float = 0.5         # passo (m) em x: só contam os trechos com pintura (vão de tracejado não pesa)
    seed: int = 0


@dataclass
class LaneLine:
    coef: np.ndarray | None       # y(x) para np.polyval (maior grau primeiro); None = interpolação linear de xs, ys
    x_min: float
    x_max: float
    rms: float
    xs: np.ndarray = field(repr=False)
    ys: np.ndarray = field(repr=False)
    fill: float = float("nan")    # evidência: candidatas / células com retorno junto à curva, nos trechos pintados

    @classmethod
    def from_polyline(cls, xy: np.ndarray) -> "LaneLine":
        """Linha dada por pontos (ex.: anotação), avaliada por interpolação linear em x."""
        xy = np.asarray(xy, dtype=np.float64)[:, :2]
        order = np.argsort(xy[:, 0], kind="stable")
        x, idx = np.unique(xy[order, 0], return_index=True)
        y = xy[order, 1][idx]
        return cls(None, float(x[0]), float(x[-1]), 0.0, x, y)

    @property
    def n_cells(self) -> int:
        return int(self.xs.size)

    def y_at(self, x) -> np.ndarray:
        if self.coef is None:
            return np.interp(x, self.xs, self.ys)
        return np.polyval(self.coef, x)

    def polyline(self, step: float = 0.5) -> np.ndarray:
        n = max(2, int(np.ceil((self.x_max - self.x_min) / step)) + 1)
        x = np.linspace(self.x_min, self.x_max, n)
        return np.column_stack([x, self.y_at(x)])


def _polyfit_robust(x: np.ndarray, y: np.ndarray, deg: int, tol: float, iters: int,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC de y(x) polinomial com todas as hipóteses avaliadas de uma vez (matriz hipóteses × pontos)."""
    k = deg + 1
    best = None
    if x.size > k:
        idx = rng.integers(0, x.size, size=(iters, k))
        xs = x[idx]
        ok = np.min(np.diff(np.sort(xs, axis=1), axis=1), axis=1) >= 0.2   # amostra mínima bem condicionada
        if ok.any():
            pw = np.arange(deg, -1, -1)
            coef = np.linalg.solve(xs[ok][:, :, None] ** pw, y[idx[ok]][:, :, None])[:, :, 0]   # (h, k), maior grau 1º
            pred = (coef[:, :, None] * x[None, None, :] ** pw[None, :, None]).sum(axis=1)
            inl = np.abs(pred - y[None, :]) < tol
            best = inl[int(np.argmax(inl.sum(axis=1)))]
    inl = best if best is not None and best.sum() > k else np.ones(x.size, bool)
    c = np.polyfit(x[inl], y[inl], deg)
    inl = np.abs(np.polyval(c, x) - y) < tol
    if inl.sum() > k:
        c = np.polyfit(x[inl], y[inl], deg)
    return c, inl


def _fit_segment(x: np.ndarray, y: np.ndarray, cfg: FitConfig, rng: np.random.Generator,
                 inliers_out: list | None = None) -> LaneLine | None:
    if x.size < cfg.min_cells or np.ptp(x) < cfg.min_length:
        return None
    deg = 2 if np.ptp(x) >= cfg.deg2_min_length else 1
    c, inl = _polyfit_robust(x, y, deg, cfg.ransac_tol, cfg.ransac_iters, rng)
    if inliers_out is not None:
        inliers_out.append(inl)
    if inl.sum() < cfg.min_cells:
        return None
    xi, yi = x[inl], y[inl]
    if np.ptp(xi) < cfg.min_length:
        return None
    slope = np.abs(np.polyval(np.polyder(c), [xi.min(), xi.max()])) if deg > 0 else np.zeros(2)
    rms = float(np.sqrt(np.mean((np.polyval(c, xi) - yi) ** 2)))
    if slope.max() > cfg.max_slope or rms > cfg.max_spread:
        return None
    return LaneLine(c, float(xi.min()), float(xi.max()), rms, xi, yi)


def _fit_cluster(x: np.ndarray, y: np.ndarray, cfg: FitConfig, rng: np.random.Generator) -> list[LaneLine]:
    """Extrai até `max_lines_per_cluster` curvas de um agrupamento, uma de cada vez (RANSAC sequencial): o ruído
    pode encadear traços e linhas vizinhas num agrupamento só."""
    out = []
    rest = np.ones(x.size, bool)
    for _ in range(cfg.max_lines_per_cluster):
        if rest.sum() < cfg.min_cells:
            break
        idx = np.flatnonzero(rest)
        got: list = []
        seg = _fit_segment(x[idx], y[idx], cfg, rng, got)
        if not got or got[0].sum() < cfg.min_cells:
            break
        rest[idx[got[0]]] = False                 # tira os inliers, sirvam ou não como linha
        if seg is not None:
            out.append(seg)
            # e tudo o que estiver na largura da marcação: a borda da mesma pintura não vira outra linha
            band = (x >= seg.x_min) & (x <= seg.x_max)
            band[band] = np.abs(seg.y_at(x[band]) - y[band]) < 2 * cfg.ransac_tol
            rest &= ~band
    return out


def _try_merge(a: LaneLine, b: LaneLine, cfg: FitConfig, rng: np.random.Generator) -> LaneLine | None:
    """Une dois segmentos (ex.: traços de uma linha tracejada) se uma única curva suave explicar os dois."""
    if a.x_min > b.x_min:
        a, b = b, a
    gap = b.x_min - a.x_max
    if gap > cfg.merge_gap:
        return None
    # teste barato antes do ajuste: na emenda, as duas curvas não podem estar lateralmente longe
    xm = 0.5 * (a.x_max + b.x_min)
    if abs(float(a.y_at(xm) - b.y_at(xm))) > cfg.merge_tol + 0.05 * max(gap, 0.0):
        return None
    x = np.concatenate([a.xs, b.xs])
    y = np.concatenate([a.ys, b.ys])
    deg = 2 if np.ptp(x) >= cfg.deg2_min_length else 1
    _, inl = _polyfit_robust(x, y, deg, cfg.ransac_tol, cfg.ransac_iters, rng)
    if inl.mean() < 0.85 or inl[:a.xs.size].mean() < 0.7 or inl[a.xs.size:].mean() < 0.7:
        return None
    return _fit_segment(x, y, cfg, rng)


def _bin_counts(line: LaneLine, cand_xy, support_xy, cfg: FitConfig):
    """Por passo de x com pintura da linha: (passos, candidatas, células com retorno) a até `fill_tol` da curva."""
    def near_bins(x, y):
        m = (x >= line.x_min) & (x <= line.x_max)
        m[m] = np.abs(line.y_at(x[m]) - y[m]) < cfg.fill_tol
        return np.floor(x[m] / cfg.fill_bin)

    bins = np.unique(np.floor(line.xs / cfg.fill_bin))
    cb, sb = near_bins(*cand_xy), near_bins(*support_xy)
    c = np.array([np.count_nonzero(cb == b) for b in bins])
    n = np.array([np.count_nonzero(sb == b) for b in bins])
    return bins, c, n


def line_fill(line: LaneLine, cand_xy: tuple[np.ndarray, np.ndarray], support_xy: tuple[np.ndarray, np.ndarray],
              cfg: FitConfig) -> float:
    """Candidatas / células com retorno a até `fill_tol` da curva, só nos passos de x que têm pintura da linha.
    Numa marcação real quase todo retorno junto à curva é pintura; numa "linha" montada com ruído, poucos são."""
    _, c, n = _bin_counts(line, cand_xy, support_xy, cfg)
    return float(c.sum() / n.sum()) if n.sum() else float("nan")


def _trim_ends(line: LaneLine, cand_xy, support_xy, cfg: FitConfig) -> LaneLine | None:
    """Corta das pontas os passos sem evidência (preenchimento < min_fill): inliers de ruído que esticavam o trecho
    observado para além da pintura."""
    bins, c, n = _bin_counts(line, cand_xy, support_xy, cfg)
    good = np.flatnonzero((n > 0) & (c >= cfg.min_fill * n))
    if good.size == 0:
        return None
    keep = (np.floor(line.xs / cfg.fill_bin) >= bins[good[0]]) & (np.floor(line.xs / cfg.fill_bin) <= bins[good[-1]])
    xi, yi = line.xs[keep], line.ys[keep]
    if xi.size < cfg.min_cells or np.ptp(xi) < cfg.min_length:
        return None
    return LaneLine(line.coef, float(xi.min()), float(xi.max()), line.rms, xi, yi)


def fit_lines(xs: np.ndarray, ys: np.ndarray, cfg: FitConfig = FitConfig(),
              support: tuple[np.ndarray, np.ndarray] | None = None) -> list[LaneLine]:
    """Linhas de faixa a partir dos pontos (x, y) das células de pintura, ordenadas da esquerda para a direita.
    Com `support` (centros das células com retorno), cada linha recebe `fill` e as abaixo de `min_fill` saem."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if xs.size < cfg.min_cells:
        return []
    rng = np.random.default_rng(cfg.seed)
    labels = DBSCAN(eps=1.0, min_samples=cfg.min_samples).fit_predict(
        np.column_stack([xs / cfg.reach_x, ys / cfg.reach_y]))
    segs = [sg for lab in np.unique(labels[labels >= 0])
            for sg in _fit_cluster(xs[labels == lab], ys[labels == lab], cfg, rng)]

    def keep_supported(lines):
        if support is None:
            return lines
        kept = []
        for sg in lines:
            sg = _trim_ends(sg, (xs, ys), support, cfg)
            if sg is not None:
                sg.fill = line_fill(sg, (xs, ys), support, cfg)
                if not sg.fill < cfg.min_fill:
                    kept.append(sg)
        return kept

    segs = keep_supported(segs)          # antes da união: segmento de ruído não se junta a traço verdadeiro
    merged = True
    while merged and len(segs) > 1:
        merged = False
        segs.sort(key=lambda s: s.x_min)
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                if (m := _try_merge(segs[i], segs[j], cfg, rng)) is not None:
                    segs = [s for k, s in enumerate(segs) if k not in (i, j)] + [m]
                    merged = True
                    break
            if merged:
                break
    return sorted(keep_supported(segs), key=lambda s: -float(s.y_at(0.5 * (s.x_min + s.x_max))))


def mask_points(mask: np.ndarray, grid: BevGrid) -> tuple[np.ndarray, np.ndarray]:
    """Centros métricos (x, y) das células marcadas de uma imagem BEV."""
    r, c = np.nonzero(mask)
    return grid.to_metric(r, c)


# ----------------------------------------------------------------------------------------
# Corredor
# ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CorridorConfig:
    x_ref: float = 6.0                          # onde (m à frente) se escolhem os limites esquerdo e direito
    max_lead: float = 20.0                      # uma linha pode começar até x_ref + max_lead (tracejado esparso)
    width_range: tuple[float, float] = (2.4, 4.8)
    y_max: float = 4.0                          # |y| máximo de um limite no ponto observado mais próximo de x_ref
    extend_m: float = 0.0                       # quanto o modelo da linha vale além do trecho observado (0 = só o visto)


@dataclass
class Corridor:
    left: LaneLine | None
    right: LaneLine | None
    x_ref: float
    width: float | None                         # só quando os dois limites foram observados
    extend_m: float = 0.0

    @property
    def status(self) -> str:
        if self.left is not None and self.right is not None:
            return "both"
        if self.left is not None:
            return "left_only"
        if self.right is not None:
            return "right_only"
        return "none"

    def bounds_at(self, x) -> tuple[np.ndarray, np.ndarray]:
        """(y esquerdo, y direito) em x; NaN fora do intervalo observado de cada limite, ampliado de `extend_m`
        (ex.: vão entre traços de uma linha tracejada)."""
        x = np.asarray(x, dtype=np.float64)
        e = self.extend_m

        def side(line):
            if line is None:
                return np.full(x.shape, np.nan)
            return np.where((x >= line.x_min - e) & (x <= line.x_max + e), line.y_at(x), np.nan)

        return side(self.left), side(self.right)

    def extrapolated_at(self, x) -> tuple[np.ndarray, np.ndarray]:
        """Para cada lado: True onde o valor de `bounds_at` vem da extensão, e não de trecho observado."""
        x = np.asarray(x, dtype=np.float64)

        def side(line):
            if line is None:
                return np.zeros(x.shape, bool)
            return (x < line.x_min) | (x > line.x_max)

        return side(self.left), side(self.right)

    def center_at(self, x) -> np.ndarray:
        """Centro do corredor onde os dois limites foram observados (NaN no resto)."""
        yl, yr = self.bounds_at(x)
        return 0.5 * (yl + yr)


def select_corridor(lines: list[LaneLine], cfg: CorridorConfig = CorridorConfig()) -> Corridor:
    """Limites do corredor do veículo: a linha mais próxima de cada lado em x_ref, com largura plausível."""
    left = right = None
    yl = yr = None
    for line in lines:
        if line.x_min > cfg.x_ref + cfg.max_lead or line.x_max < cfg.x_ref - cfg.max_lead:
            continue
        y = float(line.y_at(np.clip(cfg.x_ref, line.x_min, line.x_max)))   # ponto observado mais próximo
        if abs(y) > cfg.y_max:
            continue
        if y > 0 and (yl is None or y < yl):
            left, yl = line, y
        elif y <= 0 and (yr is None or y > yr):
            right, yr = line, y
    width = None
    if left is not None and right is not None:
        # largura num mesmo x: x_ref se os dois o cobrem, senão o ponto mais próximo observado pelos dois
        lo, hi = max(left.x_min, right.x_min), min(left.x_max, right.x_max)
        xw = float(np.clip(cfg.x_ref, lo, hi)) if lo <= hi else cfg.x_ref
        width = float(left.y_at(xw) - right.y_at(xw))
        if not cfg.width_range[0] <= width <= cfg.width_range[1]:
            # largura implausível: mantém o lado mais bem sustentado e declara o outro ausente
            if left.n_cells >= right.n_cells:
                right = None
            else:
                left = None
            width = None
    return Corridor(left, right, cfg.x_ref, width, cfg.extend_m)
