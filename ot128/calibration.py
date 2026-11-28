"""Arquivos de correção do OT128: correção angular (por unidade) e firetime (por modelo).

Correção angular (manual, apêndice A.2): CSV "Channel,Elevation,Azimuth" com 128 linhas,
em graus; a última linha pode ser o SHA-256 do arquivo. Cada unidade tem a sua, gravada no
sensor (PTC 0x05) — o arquivo do site da Hesai contém apenas os valores de projeto.

Firetime (manual, apêndice B.4): atraso de disparo de cada canal em µs, que depende do
Operational State (0 = alta resolução, 2 = padrão) e do Azimuth State do bloco. "-" indica
que o canal não dispara naquele estado.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .protocol import LASER_NUM

_SHA256_LINE = re.compile(r"^[0-9a-fA-F]{64}$")


def validate_angle_correction_sha256(text: str, *, required: bool = False) -> str | None:
    """Valida o SHA-256 opcional de uma correção angular.

    O digest é calculado sobre o texto exato anterior à linha do SHA, inclusive suas
    quebras de linha originais. A linha do digest deve ser a última linha não vazia.
    """
    matches: list[tuple[int, str, int]] = []
    offset = 0
    for raw in text.splitlines(keepends=True):
        candidate = raw.rstrip("\r\n").strip().strip("\ufeff")
        if _SHA256_LINE.fullmatch(candidate):
            matches.append((offset, candidate.lower(), len(raw)))
        offset += len(raw)

    if not matches:
        if required:
            raise ValueError("linha SHA-256 ausente ou malformada na correção angular")
        return None
    if len(matches) > 1:
        raise ValueError("correção angular contém mais de uma linha SHA-256")

    start, expected, line_len = matches[0]
    if text[start + line_len:].strip():
        raise ValueError("a linha SHA-256 deve ser a última linha da correção angular")

    actual = hashlib.sha256(text[:start].encode("utf-8")).hexdigest()
    if actual != expected:
        raise ValueError(
            "SHA-256 da correção angular não confere: "
            f"declarado {expected}, calculado {actual}"
        )
    return expected


@dataclass
class AngleCorrection:
    elevation_deg: np.ndarray  # (128,)
    azimuth_deg: np.ndarray    # (128,) offset horizontal de cada canal
    sha256: str | None = None
    source: str = ""

    @classmethod
    def from_csv_text(
        cls, text: str, source: str = "", *, require_sha: bool = False
    ) -> "AngleCorrection":
        elev = np.full(LASER_NUM, np.nan)
        azim = np.full(LASER_NUM, np.nan)
        sha = validate_angle_correction_sha256(text, required=require_sha)
        for raw in text.splitlines():
            line = raw.strip().strip("﻿")
            if not line:
                continue
            if _SHA256_LINE.match(line):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3 or not parts[0].isdigit():
                continue  # cabeçalho ("Channel,..." / "Laser id,...") ou "EEFF,1,1"
            ch = int(parts[0])
            if 1 <= ch <= LASER_NUM:
                try:
                    elev[ch - 1] = float(parts[1]) if parts[1] else np.nan
                    azim[ch - 1] = float(parts[2]) if parts[2] else np.nan
                except ValueError as exc:
                    raise ValueError(
                        f"correção angular inválida no canal {ch}: "
                        "elevação e azimute devem ser numéricos"
                    ) from exc

        problems = []
        for label, values in (("elevação", elev), ("azimute", azim)):
            invalid = np.flatnonzero(~np.isfinite(values)) + 1
            if invalid.size:
                shown = ", ".join(map(str, invalid[:10]))
                suffix = ", ..." if invalid.size > 10 else ""
                problems.append(f"{label} ausente ou não finito nos canais: {shown}{suffix}")
        if problems:
            raise ValueError("correção angular inválida: " + "; ".join(problems))
        return cls(elev, azim, sha, source)

    @classmethod
    def from_csv(cls, path: str | Path) -> "AngleCorrection":
        path = Path(path)
        # newline="" evita que a leitura normalize CRLF: a quebra original faz parte
        # do texto protegido pelo SHA-256 fornecido pelo sensor.
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            text = f.read()
        return cls.from_csv_text(text, str(path))


@dataclass
class Firetimes:
    """Tabela de atrasos de disparo em µs, indexada por [op_state][azimuth_state][canal]."""

    table_us: dict[int, np.ndarray]  # op_state -> (n_az_states, 128), NaN onde não há disparo
    source: str = ""

    def lookup_us(self, op_state: np.ndarray, az_state: np.ndarray) -> np.ndarray:
        """Atraso (µs) para arrays de (op_state, az_state) com shape (...); retorna (..., 128)."""
        out = np.full(op_state.shape + (LASER_NUM,), np.nan)
        for op, tab in self.table_us.items():
            m = op_state == op
            if m.any():
                st = np.clip(az_state[m], 0, tab.shape[0] - 1)
                out[m] = tab[st]
        return out

    @classmethod
    def from_combined_csv(cls, path: str | Path) -> "Firetimes":
        """Formato do SDK: linhas 'Operational State,...' e 'Azimuth State,...' + 128 linhas."""
        rows = list(csv.reader(io.StringIO(Path(path).read_text(encoding="utf-8-sig"))))
        ops = [int(x) for x in rows[0][1:] if x.strip()]
        azs = [int(x) for x in rows[1][1:] if x.strip()]
        data = _parse_channel_rows(rows[2:], len(ops))
        table: dict[int, np.ndarray] = {}
        for col, (op, az) in enumerate(zip(ops, azs)):
            n = max(a for o, a in zip(ops, azs) if o == op) + 1
            table.setdefault(op, np.full((n, LASER_NUM), np.nan))[az] = data[:, col]
        return cls(table, str(path))

    @classmethod
    def from_mode_csvs(cls, high_res_csv: str | Path, standard_csv: str | Path) -> "Firetimes":
        """Formato do site da Hesai: um CSV por modo, com cabeçalho 'Channel,0,1,...'."""
        table = {}
        for op, path in ((0, high_res_csv), (2, standard_csv)):
            rows = list(csv.reader(io.StringIO(Path(path).read_text(encoding="utf-8-sig"))))
            start = next(i for i, r in enumerate(rows) if r and r[0].strip().lower() == "channel")
            n_states = len([x for x in rows[start][1:] if x.strip()])
            table[op] = _parse_channel_rows(rows[start + 1:], n_states).T.copy()
        return cls(table, f"{high_res_csv} + {standard_csv}")

    @classmethod
    def load(cls, path: str | Path) -> "Firetimes":
        first = Path(path).read_text(encoding="utf-8-sig").splitlines()[0].lower()
        if first.startswith("operational state"):
            return cls.from_combined_csv(path)
        raise ValueError(f"formato de firetime não reconhecido: {path}")


def _parse_channel_rows(rows: list[list[str]], n_cols: int) -> np.ndarray:
    data = np.full((LASER_NUM, n_cols), np.nan)
    for r in rows:
        if not r or not r[0].strip().isdigit():
            continue
        ch = int(r[0])
        if not 1 <= ch <= LASER_NUM:
            continue
        for j in range(n_cols):
            v = r[j + 1].strip() if j + 1 < len(r) else "-"
            data[ch - 1, j] = np.nan if v in ("-", "") else float(v)
    return data


def default_paths(workspace: str | Path) -> dict[str, Path]:
    """Arquivos de referência baixados por scripts/fetch_vendor_files.sh."""
    ws = Path(workspace)
    return {
        "angle_design": ws / "third_party/hesai-correction/OT128_Angle-Correction-File-1.csv",
        "firetimes_sdk": ws / "third_party/HesaiLidar_SDK_2.0/correction/firetime_correction/OT128_Firetime Correction File.csv",
        "angle_nebula_unit": ws / "third_party/nebula/src/nebula_hesai/nebula_hesai_decoders/calibration/Pandar128E4X.csv",
    }
