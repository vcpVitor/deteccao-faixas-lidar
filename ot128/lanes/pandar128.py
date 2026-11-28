"""Pandar128 (Beránek, Diviš, Gruber; licença MIT): leitura parcial dos ZIPs e carregamento seguro.

Os ZIPs publicados no Hugging Face têm 30–45 GB. Aqui se leem, por HTTP Range, só o diretório central e os
arquivos escolhidos (BEV de entrada, rótulo, JSON de resolução). Os nomes vindos do ZIP são validados antes de
virarem caminho local, o CRC-32 de cada arquivo é conferido e os NPY são lidos com allow_pickle=False.

Layout local (o mesmo de dentro do ZIP): <raiz>/<split>/<trace>/<trace>_segmentation_inputs/<trace>_<k>.npy,
..._segmentation_targets/<trace>_<k>.npy (0 = fundo, 1 = branca, 2 = amarela) e <trace>_original_resolution.json.
"""
from __future__ import annotations

import json
import pickle
import re
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator

import numpy as np

HF_BASE = "https://huggingface.co/datasets/filipberanek/pandar128-lane-line-detection/resolve/main/"
ARCHIVES = ("train_part1.zip", "train_part2.zip", "train_part3.zip", "train_part4.zip",
            "validation.zip", "test.zip")
POLYLINES_RE = re.compile(r"^(?P<split>[^/]+)/(?P<trace>[^/]+)/(?P=trace)_polyline_annotation_list\.npz$")
FRAME_RE = re.compile(r"^(?P<split>[^/]+)/(?P<trace>[^/]+)/(?P=trace)_segmentation_(?P<kind>inputs|targets)/"
                      r"(?P=trace)_(?P<k>\d+)\.npy$")
RESOLUTION_RE = re.compile(r"^(?P<split>[^/]+)/(?P<trace>[^/]+)/(?P=trace)_original_resolution\.json$")


@dataclass(frozen=True)
class ZipEntry:
    name: str
    method: int
    crc32: int
    compressed_size: int
    size: int
    header_offset: int


class HttpRangeReader:
    """Leitura de trechos de um arquivo remoto. Resolve o redirecionamento do Hugging Face uma vez e reusa a URL
    assinada do CDN; se ela expirar (403), resolve de novo."""

    def __init__(self, url: str, timeout: float = 60.0, retries: int = 4):
        self.url, self.timeout, self.retries = url, timeout, retries
        self.bytes_read = 0
        self._resolve()

    def _resolve(self) -> None:
        req = urllib.request.Request(self.url, method="HEAD")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            self.final_url = r.geturl()
            self.size = int(r.headers["Content-Length"])

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        end = min(offset + length, self.size) - 1
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.final_url, headers={"Range": f"bytes={offset}-{end}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-{end}/"):
                        raise IOError(f"resposta sem o trecho pedido: HTTP {r.status} {r.headers.get('Content-Range')}")
                    data = r.read()
                if len(data) != end - offset + 1:
                    raise IOError(f"trecho incompleto: {len(data)} de {end - offset + 1} bytes")
                self.bytes_read += len(data)
                return data
            except (urllib.error.URLError, IOError, TimeoutError) as e:
                if attempt == self.retries:
                    raise
                if isinstance(e, urllib.error.HTTPError) and e.code == 403:
                    self._resolve()
                time.sleep(1.5 * (attempt + 1))
        raise AssertionError("inalcançável")


class FileRangeReader:
    """Mesma interface de HttpRangeReader sobre um arquivo local (testes)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self.bytes_read = 0

    def read(self, offset: int, length: int) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(offset)
            data = f.read(max(0, min(length, self.size - offset)))
        self.bytes_read += len(data)
        return data


def _zip64_extra(extra: bytes, size: int, csize: int, offset: int) -> tuple[int, int, int]:
    pos = 0
    while pos + 4 <= len(extra):
        hid, hlen = struct.unpack_from("<HH", extra, pos)
        if hid == 0x0001:
            vals = list(struct.unpack_from(f"<{hlen // 8}Q", extra, pos + 4))
            if size == 0xFFFFFFFF:
                size = vals.pop(0)
            if csize == 0xFFFFFFFF:
                csize = vals.pop(0)
            if offset == 0xFFFFFFFF:
                offset = vals.pop(0)
            break
        pos += 4 + hlen
    return size, csize, offset


def read_central_directory(reader) -> list[ZipEntry]:
    """Entradas do ZIP (com ZIP64) lendo só o fim do arquivo e o diretório central."""
    tail_len = min(reader.size, 65_557 + 20)
    tail = reader.read(reader.size - tail_len, tail_len)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise ValueError("fim do diretório central (EOCD) não encontrado")
    _, _, _, n_entries, cd_size, cd_offset, _ = struct.unpack_from("<HHHHIIH", tail, eocd + 4)
    if 0xFFFFFFFF in (cd_size, cd_offset) or n_entries == 0xFFFF:
        loc = eocd - 20
        if loc < 0 or tail[loc:loc + 4] != b"PK\x06\x07":
            raise ValueError("localizador ZIP64 ausente")
        z64_offset = struct.unpack_from("<Q", tail, loc + 8)[0]
        rec = reader.read(z64_offset, 56)
        if rec[:4] != b"PK\x06\x06":
            raise ValueError("registro ZIP64 do fim do diretório inválido")
        n_entries, _, cd_size, cd_offset = struct.unpack_from("<QQQQ", rec, 24)
    cd = reader.read(cd_offset, cd_size)
    entries, pos = [], 0
    for _ in range(n_entries):
        if cd[pos:pos + 4] != b"PK\x01\x02":
            raise ValueError(f"entrada do diretório central inválida na posição {pos}")
        (_, _, _, method, _, _, crc, csize, size, nlen, xlen, clen, _, _, _, offset) = struct.unpack_from(
            "<HHHHHHIIIHHHHHII", cd, pos + 4)
        name = cd[pos + 46:pos + 46 + nlen].decode("utf-8")
        extra = cd[pos + 46 + nlen:pos + 46 + nlen + xlen]
        size, csize, offset = _zip64_extra(extra, size, csize, offset)
        entries.append(ZipEntry(name, method, crc, csize, size, offset))
        pos += 46 + nlen + xlen + clen
    return entries


def fetch_entry(reader, entry: ZipEntry, extra_guess: int = 64) -> bytes:
    """Conteúdo descomprimido de uma entrada, com tamanho e CRC-32 conferidos (uma requisição na maioria dos casos)."""
    head_len = 30 + len(entry.name.encode("utf-8")) + extra_guess
    blob = reader.read(entry.header_offset, head_len + entry.compressed_size)
    if blob[:4] != b"PK\x03\x04":
        raise ValueError(f"{entry.name}: cabeçalho local inválido")
    nlen, xlen = struct.unpack_from("<HH", blob, 26)
    start = 30 + nlen + xlen
    if start + entry.compressed_size > len(blob):
        blob += reader.read(entry.header_offset + len(blob), start + entry.compressed_size - len(blob))
    raw = blob[start:start + entry.compressed_size]
    if entry.method == 0:
        data = raw
    elif entry.method == 8:
        d = zlib.decompressobj(-15)
        data = d.decompress(raw) + d.flush()
    else:
        raise ValueError(f"{entry.name}: método de compressão {entry.method} não suportado")
    if len(data) != entry.size or zlib.crc32(data) != entry.crc32:
        raise ValueError(f"{entry.name}: tamanho ou CRC-32 não conferem")
    return data


def safe_relpath(name: str) -> PurePosixPath:
    """Caminho relativo seguro para um nome vindo do ZIP (sem absoluto, '..', '\\' ou letra de unidade)."""
    p = PurePosixPath(name)
    if (not name or name.startswith("/") or "\\" in name or ":" in name or "//" in name
            or any(part in ("", ".", "..") for part in p.parts)):
        raise ValueError(f"nome inseguro no ZIP: {name!r}")
    return p


def save_index(path: str | Path, archive: str, size: int, entries: list[ZipEntry]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"archive": archive, "size": size, "entries": [asdict(e) for e in entries]},
              open(path, "w"), separators=(",", ":"))


def load_index(path: str | Path) -> tuple[int, list[ZipEntry]]:
    d = json.load(open(path))
    return int(d["size"]), [ZipEntry(**e) for e in d["entries"]]


def group_frames(entries: list[ZipEntry]) -> dict[tuple[str, str], dict]:
    """{(split, trace): {"inputs": {k: entrada}, "targets": {k: entrada}, "resolution": entrada|None,
    "polylines": entrada|None}}."""
    out: dict[tuple[str, str], dict] = {}

    def trace(m):
        return out.setdefault((m["split"], m["trace"]),
                              {"inputs": {}, "targets": {}, "resolution": None, "polylines": None})

    for e in entries:
        if m := FRAME_RE.match(e.name):
            trace(m)[m["kind"]][int(m["k"])] = e
        elif m := RESOLUTION_RE.match(e.name):
            trace(m)["resolution"] = e
        elif m := POLYLINES_RE.match(e.name):
            trace(m)["polylines"] = e
    return out


# ----------------------------------------------------------------------------------------
# Leitura local
# ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LocalFrame:
    split: str
    trace: str
    k: int
    input_path: Path
    target_path: Path


def iter_local_frames(root: str | Path, splits: tuple[str, ...] | None = None,
                      traces: tuple[str, ...] | None = None) -> Iterator[LocalFrame]:
    """Quadros baixados que têm entrada e rótulo, em ordem (split, trace, k)."""
    root = Path(root)
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir() and (splits is None or p.name in splits)):
        for trace_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            if traces is not None and trace_dir.name not in traces:
                continue
            t = trace_dir.name
            inputs = trace_dir / f"{t}_segmentation_inputs"
            targets = trace_dir / f"{t}_segmentation_targets"
            ks = sorted(int(p.stem.rsplit("_", 1)[1]) for p in inputs.glob(f"{t}_*.npy")) if inputs.is_dir() else []
            for k in ks:
                tp = targets / f"{t}_{k}.npy"
                if tp.exists():
                    yield LocalFrame(split_dir.name, t, k, inputs / f"{t}_{k}.npy", tp)


def load_frame(frame: LocalFrame) -> tuple[np.ndarray, np.ndarray]:
    """(BEV float32, rótulo uint8) de um quadro local, sem pickle."""
    x = np.load(frame.input_path, allow_pickle=False)
    y = np.load(frame.target_path, allow_pickle=False)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError(f"{frame.input_path.name}: formas incompatíveis {x.shape} e {y.shape}")
    return x.astype(np.float32, copy=False), y.astype(np.uint8, copy=False)


def load_resolution(root: str | Path, split: str, trace: str) -> dict:
    return json.load(open(Path(root) / split / trace / f"{trace}_original_resolution.json"))


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Só reconstrói arrays NumPy; qualquer outra classe ou função do pickle é recusada."""

    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"),
               ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}

    def find_class(self, module: str, name: str):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"objeto não permitido no pickle: {module}.{name}")
        return super().find_class(module, name)


def load_object_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Lê um .npz com arrays de objetos (pickle) sem executar código arbitrário: cada .npy interno é aberto pelo
    formato do NumPy e o pickle passa por um unpickler que só aceita reconstruir arrays NumPy."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            with zf.open(name) as f:
                version = np.lib.format.read_magic(f)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
                else:                       # 3.0 (cabeçalho UTF-8) não tem leitor público
                    raise ValueError(f"{name}: formato .npy {version} não suportado")
                if dtype.hasobject:
                    arr = _NumpyOnlyUnpickler(f).load()
                else:
                    arr = np.frombuffer(f.read(), dtype=dtype).reshape(shape, order="F" if fortran else "C")
            out[name.removesuffix(".npy")] = arr
    return out


def load_polylines(root: str | Path, split: str, trace: str) -> list[list[np.ndarray]]:
    """Polilinhas anotadas por quadro: lista indexada por k, cada item uma lista de arrays (N, 2) com x à frente e
    y à esquerda, em metros (pontos a ~1 m; quadros sem anotação têm lista vazia)."""
    raw = load_object_npz(Path(root) / split / trace / f"{trace}_polyline_annotation_list.npz")["data"]
    out = []
    for item in raw:
        lines = []
        for a in item:
            a = np.asarray(a, dtype=np.float64)
            if a.ndim != 2 or a.shape[1] < 2:
                raise ValueError(f"{trace}: polilinha com forma inesperada {a.shape}")
            lines.append(a[:, :2])
        out.append(lines)
    return out
