"""Saída de campo: o OT128 no rack de teto de um carro, em ruas do campus ou parado ao lado da pista do VPE.

Dois modos:
  rua   — carro andando em ruas com faixa. Mesma grade, unidade e redução do Pandar128. A rede recebe pontos de
          todas as alturas, como no treino; o clássico, só os do chão (±15 cm), o que no OT128 é possível porque
          a altura de cada ponto é conhecida — sem isso, bordas de muros e carros viram "faixas". O corredor é o
          do próprio carro.
  pista — carro parado, paralelo à pista do VPE (~1 m de largura), a 5–15 m dela: do teto (~2 m) o chão só aparece
          a partir de ~4,4 m. Só pontos do chão, células de 2 cm, várias voltas acumuladas. A faixa da pista é
          achada como um par de linhas a 0,6–1,4 m uma da outra, em qualquer posição lateral, e um objeto acima do
          chão entre as duas linhas (o VPE) tem a posição lateral medida em relação ao centro da faixa.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bev import PANDAR128_GRID, BevGrid
from .classic import CandidateConfig
from .geometry import CorridorConfig, FitConfig, LaneLine


@dataclass(frozen=True)
class FieldPreset:
    name: str
    grid: BevGrid
    candidates: CandidateConfig
    fit: FitConfig
    corridor: CorridorConfig
    z_band: tuple[float, float] | None    # pontos do BEV do clássico (m acima do chão); None = todas as alturas
    accumulate: int                       # voltas somadas por quadro (só com o carro parado)
    use_net: bool                         # a rede sempre recebe o BEV como no treino (todas as alturas)


RUA = FieldPreset("rua", PANDAR128_GRID, CandidateConfig(), FitConfig(), CorridorConfig(extend_m=8.0),
                  z_band=(-0.15, 0.15), accumulate=1, use_net=True)

# Pista do VPE vista do teto: fita/tinta fina (~2–5 cm), faixa de ~1 m, a 4–20 m do sensor. Valores iniciais,
# a calibrar com a primeira gravação; o critério por razão independe da escala de refletividade.
PISTA = FieldPreset(
    "pista", BevGrid.padded_to((3.0, 20.0), (-8.0, 8.0), 0.02),
    CandidateConfig(band_m=1.0, k_mad=3.0, t_min=0.04, local_m=(0.5, 0.8), c_min=0.0, ratio_min=1.6,
                    min_band_cells=30),
    FitConfig(reach_x=0.8, reach_y=0.06, min_cells=8, min_length=0.5, max_slope=1.0, max_spread=0.04,
              ransac_tol=0.03, deg2_min_length=3.0, merge_gap=2.0, merge_tol=0.08, fill_tol=0.04, fill_bin=0.2),
    CorridorConfig(x_ref=6.0, max_lead=10.0, width_range=(0.6, 1.4), y_max=8.0),
    z_band=(-0.05, 0.05), accumulate=10, use_net=False)

PRESETS = {p.name: p for p in (RUA, PISTA)}


@dataclass
class TrackLane:
    left: LaneLine
    right: LaneLine
    x_min: float
    x_max: float
    width: float                          # largura média no trecho visto pelas duas linhas (m)
    width_std: float

    def center_at(self, x) -> np.ndarray:
        return 0.5 * (self.left.y_at(x) + self.right.y_at(x))


def track_lanes(lines: list[LaneLine], width_range: tuple[float, float] = (0.6, 1.4), min_overlap: float = 1.0,
                max_width_std: float = 0.08) -> list[TrackLane]:
    """Faixas da pista em qualquer posição lateral: pares de linhas quase paralelas, vistas juntas por pelo menos
    `min_overlap` m, com espaçamento em `width_range`. Cada linha entra em no máximo um par (o de largura mais
    estável)."""
    cands = []
    for i, a in enumerate(lines):
        for b in lines[i + 1:]:
            lo, hi = max(a.x_min, b.x_min), min(a.x_max, b.x_max)
            if hi - lo < min_overlap:
                continue
            xs = np.linspace(lo, hi, 20)
            w = a.y_at(xs) - b.y_at(xs)
            left, right = (a, b) if w.mean() > 0 else (b, a)
            w = np.abs(w)
            if width_range[0] <= w.mean() <= width_range[1] and w.std() <= max_width_std:
                cands.append(TrackLane(left, right, float(lo), float(hi), float(w.mean()), float(w.std())))
    out, used = [], set()
    for lane in sorted(cands, key=lambda c: c.width_std):
        if id(lane.left) in used or id(lane.right) in used:
            continue
        used |= {id(lane.left), id(lane.right)}
        out.append(lane)
    return sorted(out, key=lambda c: -float(c.center_at(0.5 * (c.x_min + c.x_max))))


@dataclass
class LaneObject:
    x: float
    y: float
    offset: float                         # y do objeto − centro da faixa naquele x (m; + = à esquerda)
    points: int


def object_in_lane(xyz_road: np.ndarray, lane: TrackLane, z_range: tuple[float, float] = (0.08, 1.2),
                   margin: float = 0.0, min_points: int = 15) -> LaneObject | None:
    """Objeto acima do chão entre as duas linhas da faixa (ex.: o VPE) e seu desvio do centro da faixa.

    O centro do objeto é o meio da extensão das células de 2 cm ocupadas (percentis 5–95 das células, não dos
    pontos): visto de lado, o lado próximo do sensor tem muito mais pontos e puxaria média ou mediana para ele;
    o teto, visto de cima, cobre a largura toda."""
    p = np.asarray(xyz_road)
    m = (p[:, 2] >= z_range[0]) & (p[:, 2] <= z_range[1]) & (p[:, 0] >= lane.x_min) & (p[:, 0] <= lane.x_max)
    if not m.any():
        return None
    q = p[m]
    yl, yr = lane.left.y_at(q[:, 0]), lane.right.y_at(q[:, 0])
    inside = (q[:, 1] <= yl - margin) & (q[:, 1] >= yr + margin)
    if inside.sum() < min_points:
        return None
    q = q[inside]
    x, y = (float(np.mean(np.percentile(np.unique(np.round(q[:, k] / 0.02)) * 0.02, [5, 95]))) for k in (0, 1))
    return LaneObject(x, y, float(y - lane.center_at(x)), int(inside.sum()))
