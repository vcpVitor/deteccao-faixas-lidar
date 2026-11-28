"""BEV métrico para faixas: grade, referencial da via e rasterização.

Referencial da via (ISO 8855): x à frente, y à esquerda, z para cima, z = 0 no chão. O decoder do OT128 entrega
X à direita, Y à frente (azimute 0 = +Y, crescendo no sentido horário visto de cima) e Z para cima; `RoadFrame`
é a única conversão entre os dois.

A grade segue o Pandar128 (filipberanek/lane_lines_dataset, data_preprocessing/create_meshgrid.py):
  linha  = floor((y_max − y) / célula)  → linha 0 no limite esquerdo
  coluna = floor((x − x_min) / célula)  → coluna 0 no início do recorte à frente
e padding simétrico com zeros até múltiplos de 32 (750 × 1000 → 768 × 1024 no recorte 0–40 m × ±15 m a 4 cm).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

REDUCTIONS = ("min", "max", "mean", "count")


def reflectivity_unit(refl_u8: np.ndarray) -> np.ndarray:
    """Byte de refletividade na unidade do BEV do Pandar128: float16(byte/255), conferido em 9.526 valores
    distintos de quadros de teste e validação (não é byte/256)."""
    return (np.asarray(refl_u8, dtype=np.float64) / 255.0).astype(np.float16).astype(np.float32)


@dataclass(frozen=True)
class BevGrid:
    x_min: float = 0.0
    x_max: float = 40.0
    y_min: float = -15.0
    y_max: float = 15.0
    cell: float = 0.04
    pad: tuple[tuple[int, int], tuple[int, int]] = ((9, 9), (12, 12))   # ((topo, base), (esquerda, direita))

    @classmethod
    def padded_to(cls, x_range: tuple[float, float], y_range: tuple[float, float], cell: float,
                  multiple: int = 32) -> "BevGrid":
        """Grade com padding até múltiplos de `multiple`, como no Pandar128 (sobra ímpar vai para o fim)."""
        g = cls(x_range[0], x_range[1], y_range[0], y_range[1], cell, ((0, 0), (0, 0)))
        rows, cols = g.core_shape
        pr, pc = -rows % multiple, -cols % multiple
        return cls(x_range[0], x_range[1], y_range[0], y_range[1], cell,
                   ((pr // 2, pr - pr // 2), (pc // 2, pc - pc // 2)))

    @classmethod
    def from_resolution_json(cls, meta: Mapping) -> "BevGrid":
        """Grade de um `<trace>_original_resolution.json` do Pandar128 (fov_x, fov_y, cell_size, padding)."""
        (x0, x1), (y0, y1) = meta["fov_x"], meta["fov_y"]
        (pt, pb), (pl, pr) = meta["padding"]
        g = cls(float(x0), float(x1), float(y0), float(y1), float(meta["cell_size"]),
                ((int(pt), int(pb)), (int(pl), int(pr))))
        if "original_resolution" in meta and tuple(meta["original_resolution"]) != g.core_shape:
            raise ValueError(f"original_resolution {meta['original_resolution']} != {g.core_shape} calculado")
        return g

    @property
    def core_shape(self) -> tuple[int, int]:
        """(linhas, colunas) sem padding."""
        return (math.ceil((self.y_max - self.y_min) / self.cell - 1e-9),
                math.ceil((self.x_max - self.x_min) / self.cell - 1e-9))

    @property
    def shape(self) -> tuple[int, int]:
        rows, cols = self.core_shape
        return rows + sum(self.pad[0]), cols + sum(self.pad[1])

    def cell_of(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(linha, coluna, dentro) na imagem com padding; fora do recorte métrico, `dentro` é False."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        rows, cols = self.core_shape
        r = np.floor((self.y_max - y) / self.cell)
        c = np.floor((x - self.x_min) / self.cell)
        inside = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        r = np.where(inside, r, 0).astype(np.int64) + self.pad[0][0]
        c = np.where(inside, c, 0).astype(np.int64) + self.pad[1][0]
        return r, c, inside

    def to_pixel(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posição contínua (linha, coluna) na imagem com padding; inteiros caem no centro das células."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        return ((self.y_max - y) / self.cell - 0.5 + self.pad[0][0],
                (x - self.x_min) / self.cell - 0.5 + self.pad[1][0])

    def to_metric(self, row: np.ndarray, col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Centro métrico (x, y) de células da imagem com padding (inverso de `to_pixel`)."""
        row = np.asarray(row, dtype=np.float64)
        col = np.asarray(col, dtype=np.float64)
        return (self.x_min + (col - self.pad[1][0] + 0.5) * self.cell,
                self.y_max - (row - self.pad[0][0] + 0.5) * self.cell)

    def core_mask(self) -> np.ndarray:
        """True nas células do recorte métrico, False no padding."""
        m = np.zeros(self.shape, dtype=bool)
        rows, cols = self.core_shape
        m[self.pad[0][0]:self.pad[0][0] + rows, self.pad[1][0]:self.pad[1][0] + cols] = True
        return m


PANDAR128_GRID = BevGrid()


def rasterize(grid: BevGrid, x: np.ndarray, y: np.ndarray, values: np.ndarray | None = None,
              reduce: str = "min") -> np.ndarray:
    """Imagem BEV float32 na forma `grid.shape`, com zero nas células sem ponto.

    reduce="min" reproduz o Pandar128: o código dos autores ordena os valores em ordem decrescente e escreve em
    sequência, então fica o MENOR valor de cada célula (o comentário deles diz "máximo"; conferido no NumPy).
    """
    if reduce not in REDUCTIONS:
        raise ValueError(f"reduce deve ser um de {REDUCTIONS}")
    h, w = grid.shape
    r, c, inside = grid.cell_of(x, y)
    flat = r[inside] * w + c[inside]
    if reduce == "count":
        return np.bincount(flat, minlength=h * w).astype(np.float32).reshape(h, w)
    v = np.asarray(values, dtype=np.float64)[inside]
    if reduce == "mean":
        s = np.bincount(flat, weights=v, minlength=h * w)
        n = np.bincount(flat, minlength=h * w)
        out = np.divide(s, n, out=np.zeros(h * w), where=n > 0)
    else:
        out = np.full(h * w, np.inf if reduce == "min" else -np.inf)
        (np.minimum if reduce == "min" else np.maximum).at(out, flat, v)
        out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32).reshape(h, w)


@dataclass(frozen=True)
class RoadFrame:
    """Transformação rígida do referencial do OT128 para o da via: p_via = R @ p_sensor + t."""

    R: np.ndarray
    t: np.ndarray

    @classmethod
    def from_ground(cls, normal: np.ndarray, d: float, forward_azimuth_deg: float = 0.0) -> "RoadFrame":
        """Plano do chão no referencial do sensor (n·p + d = 0, n apontando para o sensor, d = altura do sensor;
        ver ot128.processing.GroundModel). `forward_azimuth_deg` é o azimute do sensor (0 = +Y, 90 = +X, como no
        decoder) que vira o +x da via; a origem fica no chão, sob o sensor."""
        n = np.asarray(normal, dtype=np.float64)
        n = n / np.linalg.norm(n)
        az = math.radians(forward_azimuth_deg)
        f = np.array([math.sin(az), math.cos(az), 0.0])
        f = f - (f @ n) * n
        f /= np.linalg.norm(f)
        left = np.cross(n, f)
        return cls(np.stack([f, left, n]), np.array([0.0, 0.0, float(d)]))

    @classmethod
    def level(cls, height: float, forward_azimuth_deg: float = 0.0) -> "RoadFrame":
        """Sensor em pé e nivelado, origem óptica a `height` metros do chão."""
        return cls.from_ground(np.array([0.0, 0.0, 1.0]), height, forward_azimuth_deg)

    def apply(self, xyz: np.ndarray) -> np.ndarray:
        return np.asarray(xyz, dtype=np.float64) @ self.R.T + self.t


def points_to_bev(xyz_sensor: np.ndarray, refl_u8: np.ndarray, frame: RoadFrame, grid: BevGrid = PANDAR128_GRID,
                  z_band: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Nuvem do OT128 → (BEV no formato do Pandar128, contagem de pontos por célula).

    Mesma grade, mesma unidade (float16(byte/255)) e mesma redução (menor valor da célula) da entrada usada no
    treino. Como no Pandar128, por padrão entram pontos de todas as alturas; `z_band` (m, no referencial da via)
    restringe, por exemplo, à vizinhança do chão quando o plano é conhecido."""
    p = frame.apply(xyz_sensor)
    keep = np.ones(len(p), bool) if z_band is None else (p[:, 2] >= z_band[0]) & (p[:, 2] <= z_band[1])
    x, y = p[keep, 0], p[keep, 1]
    v = reflectivity_unit(np.asarray(refl_u8)[keep])
    return rasterize(grid, x, y, v, "min"), rasterize(grid, x, y, reduce="count")
