"""CRC-32/MPEG-2 (poly 0x04C11DB7, init 0xFFFFFFFF, sem reflexão, xorout 0).

O OT128 usa este CRC no Body, na seção Functional Safety e na cauda (manual, seção 3.1.2).
A versão vetorizada processa N pacotes de uma vez (um laço por byte, não por pacote).
"""
from __future__ import annotations

import numpy as np

_POLY = 0x04C11DB7


def _make_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.uint32)
    for i in range(256):
        c = i << 24
        for _ in range(8):
            c = ((c << 1) ^ _POLY) if (c & 0x80000000) else (c << 1)
            c &= 0xFFFFFFFF
        table[i] = c
    return table


TABLE = _make_table()


def crc32_mpeg2(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ int(TABLE[((crc >> 24) ^ b) & 0xFF])
    return crc


def crc32_mpeg2_rows(rows: np.ndarray) -> np.ndarray:
    """CRC de cada linha de uma matriz uint8 (N, L). Retorna uint32 (N,)."""
    rows = np.ascontiguousarray(rows, dtype=np.uint8)
    crc = np.full(rows.shape[0], 0xFFFFFFFF, dtype=np.uint32)
    for j in range(rows.shape[1]):
        idx = ((crc >> np.uint32(24)) ^ rows[:, j].astype(np.uint32)) & np.uint32(0xFF)
        crc = (crc << np.uint32(8)) ^ TABLE[idx]
    return crc


assert crc32_mpeg2(b"123456789") == 0x0376E6E7, "vetor de teste do CRC-32/MPEG-2"
