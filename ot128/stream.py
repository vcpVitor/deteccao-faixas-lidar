"""Montagem de quadros em fluxo (memória constante) para capturas longas e para uso ao vivo.

Cada pacote recebe um azimute contínuo ("desenrolado") calculado incrementalmente. Um quadro k é
emitido quando chega um pacote com azimute além de cut + 360·(k+1) + margem; então só a janela
[cut + 360k − margem, cut + 360(k+1) + margem] é decodificada e os pontos são filtrados pelo azimute
corrigido de cada um (corte espacial nítido, como o Nebula). A margem cobre o maior offset de canal
(≈ 4,7°) mais a correção de firetime (≈ 0,2°).
"""
from __future__ import annotations

from collections import deque
from typing import Iterable, Iterator, Optional

import numpy as np

from . import protocol as P
from .decoder import DecodeConfig, Frame, fields_to_points, parse_fields, stack_payloads


class FrameStream:
    def __init__(self, cfg: DecodeConfig, cut_deg: float = 0.0, margin_deg: float = 8.0):
        self.cfg = cfg
        self.cut = cut_deg
        self.margin = margin_deg
        self.buf: deque[tuple[float, float, bytes, int]] = deque()   # (unwrap bloco1, unwrap bloco2, payload, host_ns)
        self._last_raw: Optional[int] = None
        self._acc = 0.0
        self.sign: Optional[int] = None
        self._sign_votes = 0
        self.next_frame: Optional[int] = None
        self.packets_in = 0
        self.packets_rejected = 0

    def _unwrap(self, raw_az: int) -> float:
        if self._last_raw is None:
            self._acc = raw_az / 100.0
        else:
            d = (raw_az - self._last_raw + 18000) % 36000 - 18000
            self._acc += d / 100.0
            if d != 0 and self.sign is None:      # decide o sentido de rotação pelos primeiros deltas
                self._sign_votes += 1 if d > 0 else -1
                if abs(self._sign_votes) >= 20:
                    self.sign = 1 if self._sign_votes > 0 else -1
        self._last_raw = raw_az
        return self._acc

    def _fid(self, v: np.ndarray | float, sign: int):
        return np.floor((sign * np.asarray(v) - sign * self.cut) / 360.0).astype(np.int64)

    def feed(self, payload: bytes, host_ns: int = 0) -> list[Frame]:
        self.packets_in += 1
        if not P.is_ot128_payload(payload):
            self.packets_rejected += 1
            return []
        lay = P.layout_for_flags(payload[11])
        a1 = payload[lay.body] | (payload[lay.body + 1] << 8)
        a2 = payload[lay.body + lay.block_stride] | (payload[lay.body + lay.block_stride + 1] << 8)
        u1 = self._unwrap(a1)
        u2 = self._unwrap(a2)
        self.buf.append((u1, u2, payload, host_ns))
        if self.sign is None:
            return []
        s = self.sign
        if self.next_frame is None:
            # o primeiro quadro começa no primeiro corte observado (descarta o quadro parcial inicial)
            self.next_frame = int(self._fid(self.buf[0][0], s)) + 1
        out = []
        while s * u2 >= s * self.cut + 360.0 * (self.next_frame + 1) + self.margin:
            fr = self._emit(self.next_frame)
            if fr is not None:
                out.append(fr)
            self.next_frame += 1
        return out

    def flush(self) -> list[Frame]:
        """Fim do fluxo: emite o quadro pendente se os dados chegaram ao fim dele (sem a margem)."""
        if self.sign is None or self.next_frame is None or not self.buf:
            return []
        s, last = self.sign, self.buf[-1][1]
        if s * last >= s * self.cut + 360.0 * (self.next_frame + 1):
            fr = self._emit(self.next_frame)
            self.next_frame += 1
            if fr is not None:
                fr.points.meta["end_margin_complete"] = False
                return [fr]
        return []

    def _emit(self, k: int) -> Optional[Frame]:
        s = self.sign
        lo = s * self.cut + 360.0 * k - self.margin
        hi = s * self.cut + 360.0 * (k + 1) + self.margin
        win = [item for item in self.buf if lo <= s * item[1] and s * item[0] <= hi]
        # descarta do buffer o que não será mais necessário (antes do início do próximo quadro − margem)
        keep_from = lo + 360.0
        while self.buf and s * self.buf[0][1] < keep_from:
            self.buf.popleft()
        if not win:
            return None
        raw, lay, keep = stack_payloads([w[2] for w in win])
        f = parse_fields(raw, lay)
        bu = np.array([[win[i][0], win[i][1]] for i in keep])
        pts = fields_to_points(f, self.cfg, block_unwrapped=bu, sign=s)
        sel = self._fid(pts.unwrapped_azimuth, s) == k
        p = pts.select(np.flatnonzero(sel))
        p.meta["host_ns_first"] = int(win[0][3])
        p.meta["host_ns_last"] = int(win[-1][3])
        p.meta["packets"] = len(keep)
        return Frame(p, k, complete=True, start_time_ns=int(p.timestamp_ns.min()) if len(p) else 0)


def iter_frames(payloads: Iterable[tuple[int, bytes]], cfg: DecodeConfig, cut_deg: float = 0.0,
                max_frames: Optional[int] = None) -> Iterator[Frame]:
    """Itera quadros completos a partir de (host_ns, payload)."""
    fs = FrameStream(cfg, cut_deg)
    n = 0
    for host_ns, payload in payloads:
        for fr in fs.feed(payload, host_ns):
            yield fr
            n += 1
            if max_frames is not None and n >= max_frames:
                return
    yield from fs.flush()


def iter_frames_pcap(path: str, cfg: DecodeConfig, port: int = P.DEFAULT_UDP_PORT, cut_deg: float = 0.0,
                     max_frames: Optional[int] = None) -> Iterator[Frame]:
    from .pcap import iter_udp
    return iter_frames(((r.ts_ns, r.payload) for r in iter_udp(path, dst_port=port)), cfg, cut_deg, max_frames)


def imu_from_pcap(path: str, port: int = P.DEFAULT_UDP_PORT, chunk: int = 20_000) -> dict[str, np.ndarray]:
    """Amostras do IMU de uma gravação do OT128, uma por amostra do sensor (pacotes seguidos repetem a mesma
    amostra; fica a primeira). host_ns: relógio de quem gravou (o mesmo de host_s dos quadros); imu_us: relógio do
    IMU; gyro_dps e acc_g: (N, 3) nos eixos do sensor (Z = eixo de rotação). Lê em blocos de `chunk` pacotes."""
    from .pcap import iter_udp
    partes: list[tuple[np.ndarray, ...]] = []
    pay: list[bytes] = []
    ts: list[int] = []

    def flush():
        if pay:
            raw, lay, idx = stack_payloads(pay)
            if len(idx) and lay.imu is not None:
                f = parse_fields(raw, lay)
                partes.append((np.asarray(ts, np.int64)[idx], f.imu["timestamp_us"], f.imu["gyro_dps"], f.imu["acc_g"]))
            pay.clear()
            ts.clear()

    for r in iter_udp(path, dst_port=port):
        pay.append(r.payload)
        ts.append(r.ts_ns)
        if len(pay) >= chunk:
            flush()
    flush()
    if not partes:
        return {"host_ns": np.zeros(0, np.int64), "imu_us": np.zeros(0, np.int64),
                "gyro_dps": np.zeros((0, 3)), "acc_g": np.zeros((0, 3))}
    host, imu_us, gyro, acc = (np.concatenate(c) for c in zip(*partes))
    novo = np.r_[True, np.diff(imu_us) != 0]
    return {"host_ns": host[novo], "imu_us": imu_us[novo], "gyro_dps": gyro[novo], "acc_g": acc[novo]}
