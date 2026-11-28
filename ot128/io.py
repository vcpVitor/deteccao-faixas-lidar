"""Exportação/importação de nuvens: PCD (PCL/CloudCompare), PLY e NPZ, sem dependências extras."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

_PCD_TYPES = {  # dtype -> (TYPE, SIZE)
    np.dtype(np.float32): ("F", 4), np.dtype(np.float64): ("F", 8),
    np.dtype(np.uint8): ("U", 1), np.dtype(np.uint16): ("U", 2), np.dtype(np.uint32): ("U", 4),
    np.dtype(np.int8): ("I", 1), np.dtype(np.int16): ("I", 2), np.dtype(np.int32): ("I", 4),
    np.dtype(np.int64): ("I", 8), np.dtype(np.uint64): ("U", 8),
}


def points_to_columns(points, fields=("x", "y", "z", "intensity", "ring", "timestamp")) -> dict[str, np.ndarray]:
    """Converte ot128.decoder.Points em colunas com tipos amigáveis ao PCL/ROS.

    'timestamp' vira float64 em segundos (convenção do driver Hesai); 'time' vira float32
    relativo ao primeiro ponto (convenção usada por FAST-LIO/LIO-SAM).
    """
    cols = {}
    for f in fields:
        if f == "timestamp":
            cols[f] = points.timestamp_ns.astype(np.float64) * 1e-9
        elif f == "time":
            cols[f] = ((points.timestamp_ns - points.timestamp_ns.min()) * 1e-9).astype(np.float32)
        elif f == "intensity":
            cols[f] = points.intensity.astype(np.float32)
        elif f == "ring":
            cols[f] = points.ring.astype(np.uint16)
        else:
            cols[f] = np.asarray(getattr(points, f))
    return cols


def save_pcd(path: str | Path, cols: Mapping[str, np.ndarray]) -> None:
    names = list(cols)
    n = len(next(iter(cols.values())))
    arrs = [np.ascontiguousarray(cols[k]) for k in names]
    dtype = np.dtype([(k, a.dtype) for k, a in zip(names, arrs)])
    rec = np.empty(n, dtype=dtype)
    for k, a in zip(names, arrs):
        rec[k] = a
    types = [_PCD_TYPES[a.dtype] for a in arrs]
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
        f"FIELDS {' '.join(names)}\nSIZE {' '.join(str(s) for _, s in types)}\n"
        f"TYPE {' '.join(t for t, _ in types)}\nCOUNT {' '.join('1' for _ in names)}\n"
        f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def load_pcd(path: str | Path) -> dict[str, np.ndarray]:
    """Lê PCD ascii ou binary (não compactado)."""
    with open(path, "rb") as f:
        hdr = {}
        while True:
            raw_line = f.readline()
            if raw_line == b"":
                raise ValueError(f"PCD inválido ({path}): fim do arquivo antes do cabeçalho DATA")
            line = raw_line.decode("ascii", "replace").strip()
            if not line or line.startswith("#"):
                continue
            k, *v = line.split()
            hdr[k.upper()] = v
            if k.upper() == "DATA":
                break
        names, sizes, types = hdr["FIELDS"], [int(s) for s in hdr["SIZE"]], hdr["TYPE"]
        counts = [int(c) for c in hdr.get("COUNT", ["1"] * len(names))]
        n = int(hdr["POINTS"][0])
        tmap = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4",
                ("U", 8): "<u8", ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4", ("I", 8): "<i8"}
        dtype = np.dtype([(nm, tmap[(t, s)], (c,) if c > 1 else ()) for nm, t, s, c in zip(names, types, sizes, counts)])
        mode = hdr["DATA"][0].lower()
        if mode == "binary":
            rec = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype, count=n)
        elif mode == "ascii":
            rec = np.loadtxt(f, dtype=dtype, ndmin=1)
        else:
            raise ValueError(f"PCD {mode} não suportado (use 'pcl_convert_pcd_ascii_binary')")
    return {nm: np.asarray(rec[nm]) for nm in names}


def save_ply(path: str | Path, cols: Mapping[str, np.ndarray]) -> None:
    """PLY binário little-endian (abre no CloudCompare, MeshLab e Open3D)."""
    tmap = {np.dtype(np.float32): "float", np.dtype(np.float64): "double", np.dtype(np.uint8): "uchar",
            np.dtype(np.uint16): "ushort", np.dtype(np.uint32): "uint", np.dtype(np.int32): "int",
            np.dtype(np.int16): "short", np.dtype(np.int8): "char"}
    names = list(cols)
    arrs = [np.ascontiguousarray(cols[k]) for k in names]
    n = len(arrs[0])
    rec = np.empty(n, dtype=[(k, a.dtype.newbyteorder("<")) for k, a in zip(names, arrs)])
    for k, a in zip(names, arrs):
        rec[k] = a
    props = "".join(f"property {tmap[a.dtype]} {k}\n" for k, a in zip(names, arrs))
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n{props}end_header\n".encode())
        f.write(rec.tobytes())


def save_npz(path: str | Path, cols: Mapping[str, np.ndarray], **meta) -> None:
    np.savez_compressed(path, **cols, **{f"meta_{k}": np.asarray(v) for k, v in meta.items()})
