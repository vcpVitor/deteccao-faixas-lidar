"""Processamento clássico de nuvens de pontos para os exemplos 03–10 (NumPy/SciPy/Open3D).

Todas as funções recebem arrays (N,3) float e devolvem máscaras/índices, para encadear etapas sem
copiar atributos (intensidade, anel, timestamp) — use `Points.select(mask)` para levá-los junto.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

# ----------------------------------------------------------------------------------------
# 03–04: alcance e pontos inválidos
# ----------------------------------------------------------------------------------------

def range_mask(xyz: np.ndarray, r_min: float = 0.3, r_max: float = 50.0, horizontal: bool = False,
               z_min: float = -np.inf, z_max: float = np.inf) -> np.ndarray:
    """Mantém pontos com distância (3D, ou só no plano XY) em [r_min, r_max] e z em [z_min, z_max]."""
    r = np.hypot(xyz[:, 0], xyz[:, 1]) if horizontal else np.linalg.norm(xyz, axis=1)
    return (r >= r_min) & (r <= r_max) & (xyz[:, 2] >= z_min) & (xyz[:, 2] <= z_max)


def valid_mask(xyz: np.ndarray, distance: np.ndarray | None = None) -> np.ndarray:
    """Remove NaN/Inf e o ponto (0,0,0) — o HesaiLidar_SDK_2.0 entrega retornos vazios como origem."""
    ok = np.isfinite(xyz).all(axis=1) & ~np.all(xyz == 0, axis=1)
    if distance is not None:
        ok &= distance > 0
    return ok


# ----------------------------------------------------------------------------------------
# 05–06: ruído e voxel
# ----------------------------------------------------------------------------------------

def statistical_outlier_mask(xyz: np.ndarray, k: int = 16, std_ratio: float = 2.0) -> np.ndarray:
    """Outlier estatístico (como PCL StatisticalOutlierRemoval): distância média aos k vizinhos."""
    d, _ = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    mean_d = d[:, 1:].mean(axis=1)
    return mean_d <= mean_d.mean() + std_ratio * mean_d.std()


def radius_outlier_mask(xyz: np.ndarray, radius: float = 0.3, min_neighbors: int = 3,
                        scale_with_range: bool = True) -> np.ndarray:
    """Remove pontos com poucos vizinhos. Com `scale_with_range`, o raio cresce com a distância
    (≈ 0,2° de espaçamento angular), para não apagar objetos distantes que são naturalmente esparsos."""
    tree = cKDTree(xyz)
    if not scale_with_range:
        counts = tree.query_ball_point(xyz, radius, return_length=True, workers=-1)
        return counts - 1 >= min_neighbors
    r = np.linalg.norm(xyz, axis=1)
    radii = np.maximum(radius, r * np.tan(np.deg2rad(0.2)) * 4)
    counts = tree.query_ball_point(xyz, radii, return_length=True, workers=-1)
    return counts - 1 >= min_neighbors


def voxel_downsample(xyz: np.ndarray, voxel: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Centróide por voxel. Retorna (pontos_reduzidos, índice_do_voxel_de_cada_ponto_original)."""
    keys = np.floor(xyz / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    sums = np.zeros((counts.size, 3))
    np.add.at(sums, inv, xyz)
    return sums / counts[:, None], inv


# ----------------------------------------------------------------------------------------
# 07–08: solo e objetos acima do solo
# ----------------------------------------------------------------------------------------

@dataclass
class GroundModel:
    normal: np.ndarray            # unitária, apontando para o lado do sensor ("para cima")
    d: float                      # plano: n·p + d = 0;  altura de p acima do solo = n·p + d
    inliers: int
    extent_m2: float
    candidates: list = field(default_factory=list)

    def height(self, xyz: np.ndarray) -> np.ndarray:
        return xyz @ self.normal + self.d

    @property
    def sensor_height(self) -> float:
        return self.d                 # altura da origem do sensor acima do plano


def _plane_ransac(xyz: np.ndarray, thresh: float, iters: int, rng: np.random.Generator,
                  max_tilt_deg: float) -> tuple[np.ndarray, float, np.ndarray] | None:
    best = None
    n_pts = len(xyz)
    cos_tilt = np.cos(np.deg2rad(max_tilt_deg))
    for _ in range(iters):
        s = xyz[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if abs(n[2]) < cos_tilt:          # só planos ~horizontais no referencial do sensor
            continue
        d = -n @ s[0]
        inl = np.abs(xyz @ n + d) < thresh
        c = int(inl.sum())
        if best is None or c > best[0]:
            best = (c, n, d, inl)
    if best is None:
        return None
    # refino por mínimos quadrados (SVD) nos inliers
    P = xyz[best[3]]
    cen = P.mean(axis=0)
    n = np.linalg.svd(P - cen, full_matrices=False)[2][-1]
    d = -n @ cen
    inl = np.abs(xyz @ n + d) < thresh
    return n, d, inl


def segment_ground(xyz: np.ndarray, thresh: float = 0.06, iters: int = 300, n_planes: int = 3,
                   max_tilt_deg: float = 8.0, min_sensor_height: float = 0.15,
                   up_hint: np.ndarray | None = None, seed: int = 0) -> tuple[np.ndarray, GroundModel | None]:
    """Segmenta o solo como o plano ~horizontal de MAIOR EXTENSÃO a pelo menos `min_sensor_height`
    da origem do sensor.

    Detalhes que importam no OT128:
      - a faixa |z| < min_sensor_height é excluída antes do RANSAC: ali os canais quase horizontais
        (0,125° de resolução vertical perto de 0°) formam "cones" densos que o RANSAC confunde com planos;
      - os semiespaços abaixo (z<0) e acima (z>0) são testados separadamente, e o normal é orientado
        para o lado do sensor — funciona com o sensor em pé ou invertido;
      - `up_hint` (ex.: gravidade do IMU) restringe a escolha ao plano que deixa o sensor "em cima".
    Retorna (máscara_do_solo, modelo).
    """
    rng = np.random.default_rng(seed)
    cands = []
    for side in (-1.0, 1.0):
        sub = xyz[side * xyz[:, 2] > min_sensor_height]
        if len(sub) > 60_000:
            sub = sub[rng.choice(len(sub), 60_000, replace=False)]
        remaining = np.ones(len(sub), bool)
        for _ in range(n_planes):
            idx = np.flatnonzero(remaining)
            if len(idx) < 300:
                break
            res = _plane_ransac(sub[idx], thresh, iters, rng, max_tilt_deg)
            if res is None:
                break
            n, d, inl = res
            if d < 0:                     # normal apontando para o lado da origem (sensor)
                n, d = -n, -d
            P = sub[idx[inl]]
            u = np.cross(n, [1.0, 0, 0]); u /= np.linalg.norm(u); v = np.cross(n, u)
            a, b = P @ u, P @ v
            extent = float(np.ptp(np.percentile(a, [2, 98])) * np.ptp(np.percentile(b, [2, 98])))
            ok_side = up_hint is None or float(n @ (up_hint / np.linalg.norm(up_hint))) > 0
            ok = bool(d >= min_sensor_height and ok_side and inl.sum() >= 200)
            cands.append({"side": "z<0" if side < 0 else "z>0", "normal": n.round(4).tolist(),
                          "sensor_height_m": round(float(d), 3), "inliers": int(inl.sum()),
                          "extent_m2": round(extent, 1), "accepted": ok, "_model": (n, float(d))})
            remaining[idx[inl]] = False
    ok = [c for c in cands if c["accepted"]]
    best = max(ok, key=lambda c: c["extent_m2"]) if ok else None
    model = None
    if best is not None:
        n, d = best["_model"]
        model = GroundModel(n, d, best["inliers"], best["extent_m2"], [])
    for c in cands:
        c.pop("_model", None)
    if model is None:
        return np.zeros(len(xyz), bool), None
    model.candidates = cands
    return np.abs(model.height(xyz)) < thresh, model


def above_ground_mask(xyz: np.ndarray, ground: GroundModel, h_min: float = 0.15, h_max: float = 2.5) -> np.ndarray:
    h = ground.height(xyz)
    return (h > h_min) & (h < h_max)


# ----------------------------------------------------------------------------------------
# 09: agrupamento
# ----------------------------------------------------------------------------------------

def euclidean_clusters(xyz: np.ndarray, tol: float = 0.4, min_size: int = 20, max_size: int = 200_000) -> np.ndarray:
    """Agrupamento euclidiano (como pcl::EuclideanClusterExtraction) via componentes conexas
    do grafo de vizinhança com raio `tol`. Retorna rótulo por ponto (-1 = ruído/descartado)."""
    if len(xyz) == 0:
        return np.empty(0, dtype=np.int64)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    tree = cKDTree(xyz)
    pairs = tree.query_pairs(tol, output_type="ndarray")
    n = len(xyz)
    g = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    counts = np.bincount(lab)
    keep = (counts >= min_size) & (counts <= max_size)
    out = np.where(keep[lab], lab, -1)
    # renumera 0..K-1 por tamanho decrescente
    ids = [i for i in np.argsort(-counts) if keep[i]]
    remap = -np.ones(lab.max() + 1, dtype=np.int64)
    remap[ids] = np.arange(len(ids))
    return np.where(out >= 0, remap[np.maximum(out, 0)], -1)


def dbscan_clusters(xyz: np.ndarray, eps: float = 0.4, min_points: int = 10) -> np.ndarray:
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
    return np.asarray(pc.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))


# ----------------------------------------------------------------------------------------
# 10: caixas 3D
# ----------------------------------------------------------------------------------------

@dataclass
class Box3D:
    label: int
    center: np.ndarray       # (3,) no referencial do sensor
    size: np.ndarray         # (comprimento, largura, altura) ao longo de (eixo1, eixo2, vertical)
    yaw: float               # rad, rotação do eixo1 em torno da vertical
    n_points: int
    range_m: float           # distância horizontal do sensor ao ponto mais próximo
    corners: np.ndarray      # (8,3)

    def as_dict(self) -> dict:
        return {"label": self.label, "center": self.center.round(3).tolist(), "size": self.size.round(3).tolist(),
                "yaw_deg": round(float(np.degrees(self.yaw)), 2), "n_points": self.n_points, "range_m": round(self.range_m, 3)}


def oriented_box(xyz: np.ndarray, label: int, up: np.ndarray = np.array([0.0, 0.0, 1.0]),
                 method: str = "min_area") -> Box3D:
    """Caixa orientada com eixo vertical fixo (`up`): projeta no plano horizontal e escolhe o retângulo
    de menor área entre as orientações das arestas do fecho convexo (rotating calipers)."""
    from scipy.spatial import ConvexHull
    up = up / np.linalg.norm(up)
    e1 = np.cross(up, [0.0, 1.0, 0.0]) if abs(up[1]) < 0.9 else np.cross(up, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    P2 = np.stack([xyz @ e1, xyz @ e2], axis=1)
    h = xyz @ up
    best = None
    try:
        hull = P2[ConvexHull(P2).vertices]
        angles = [np.arctan2(*(hull[(i + 1) % len(hull)] - hull[i])[::-1]) for i in range(len(hull))] if method == "min_area" else [0.0]
    except Exception:  # noqa: BLE001 - poucos pontos/colineares
        hull, angles = P2, [0.0]
    for a in angles:
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, s], [-s, c]])
        Q = hull @ R.T
        lo, hi = Q.min(axis=0), Q.max(axis=0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, a, lo, hi, R)
    _, a, lo, hi, R = best
    ctr2 = R.T @ ((lo + hi) / 2)
    size2 = hi - lo
    if size2[1] > size2[0]:                     # comprimento = maior lado
        size2 = size2[::-1]
        a += np.pi / 2
    hlo, hhi = h.min(), h.max()
    center = ctr2[0] * e1 + ctr2[1] * e2 + up * (hlo + hhi) / 2
    size = np.array([size2[0], size2[1], hhi - hlo])
    ax1 = np.cos(a) * e1 + np.sin(a) * e2
    ax2 = np.cross(up, ax1)
    corners = np.array([center + sx * size[0] / 2 * ax1 + sy * size[1] / 2 * ax2 + sz * size[2] / 2 * up
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return Box3D(label, center, size, float(a), len(xyz), float(np.hypot(P2[:, 0], P2[:, 1]).min()), corners)


def boxes_from_labels(xyz: np.ndarray, labels: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> list[Box3D]:
    if len(labels) == 0:
        return []
    return [oriented_box(xyz[labels == k], int(k), up) for k in range(labels.max() + 1)] if labels.max() >= 0 else []
