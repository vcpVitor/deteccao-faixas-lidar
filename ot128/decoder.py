"""Decodificação vetorizada (NumPy) de pacotes do OT128 em nuvens de pontos.

Implementa o método da seção 3.1.4 do manual (O01-en-260810):
  azimute = azimute de referência do bloco + offset do canal (correção angular)
            + atraso de disparo do canal (firetime) x velocidade angular do rotor
  elevação = elevação do canal (correção angular)
  x = d·cos(el)·sin(az),  y = d·cos(el)·cos(az),  z = d·sin(el)
Eixos do sensor (figura 2 do manual): Z = eixo de rotação (para cima), Y = 0° de azimute,
X à direita. É a mesma convenção do HesaiLidar_SDK_2.0 e do Nebula; para o padrão ROS
(REP-103, X à frente) configure uma única rotação estática de -90° em Z na árvore TF
(o template ``scripts/run_ros2_driver.sh`` contém o ponto de partida, ainda não calibrado).

Timestamps por ponto (apêndice B): t0 do pacote (Date & Time + UTC Fractional Seconds),
início do bloco (B.3) e atraso de disparo do canal (B.4).
"""
from __future__ import annotations

import calendar
import zlib
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from . import protocol as P
from .calibration import AngleCorrection, Firetimes
from .crc import crc32_mpeg2_rows


# ----------------------------------------------------------------------------------------
# Empilhamento e parsing dos campos por pacote
# ----------------------------------------------------------------------------------------

def stack_payloads(payloads: Iterable[bytes]) -> tuple[np.ndarray, P.Layout, np.ndarray]:
    """Filtra payloads válidos do OT128 e empilha numa matriz (N, L) uint8.

    Retorna (matriz, layout, índices aceitos). Usa o tamanho/flags do primeiro pacote válido;
    pacotes com layout diferente são descartados (contados como inválidos pelo chamador).
    """
    payloads = list(payloads)
    layout = None
    keep = []
    for i, p in enumerate(payloads):
        if not P.is_ot128_payload(p):
            continue
        if layout is None:
            layout = P.layout_for_flags(p[11])
        if len(p) == layout.size and p[11] == layout.flags:
            keep.append(i)
    if layout is None:
        raise ValueError("nenhum pacote OT128 (protocolo 1.4, 128 canais) encontrado")
    raw = np.frombuffer(b"".join(payloads[i] for i in keep), dtype=np.uint8).reshape(len(keep), layout.size)
    return raw, layout, np.asarray(keep, dtype=np.int64)


def _u16(raw: np.ndarray, off: int) -> np.ndarray:
    return raw[:, off].astype(np.uint16) | (raw[:, off + 1].astype(np.uint16) << 8)


def _u32(raw: np.ndarray, off: int) -> np.ndarray:
    return (raw[:, off].astype(np.uint32) | (raw[:, off + 1].astype(np.uint32) << 8)
            | (raw[:, off + 2].astype(np.uint32) << 16) | (raw[:, off + 3].astype(np.uint32) << 24))


def _i16(raw: np.ndarray, off: int) -> np.ndarray:
    return _u16(raw, off).view(np.int16)


def _utc_to_ns(dt: np.ndarray, frac_us: np.ndarray) -> np.ndarray:
    """Converte Date & Time (N,6) + fração (µs) em ns desde a época Unix.

    Se o byte do ano for 0, os bytes 2..5 são segundos Unix big-endian (mesma regra do SDK).
    """
    out = np.zeros(dt.shape[0], dtype=np.int64)
    uniq, inv = np.unique(dt, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    secs = np.zeros(len(uniq), dtype=np.int64)
    for k, row in enumerate(uniq):
        y, mo, d, h, mi, s = (int(v) for v in row)
        if y == 0:
            secs[k] = int.from_bytes(bytes(row[2:6]), "big")
        else:
            try:
                secs[k] = calendar.timegm((1900 + y, mo, d, h, mi, s, 0, 0, 0))
            except (ValueError, OverflowError):
                secs[k] = 0
    out[:] = secs[inv] * 1_000_000_000 + frac_us.astype(np.int64) * 1000
    return out


@dataclass
class PacketFields:
    layout: P.Layout
    azimuth_raw: np.ndarray        # (N, 2) uint16, 0,01°
    distance_raw: np.ndarray       # (N, 2, 128) uint16, unidades de 4 mm
    reflectivity: np.ndarray       # (N, 2, 128) uint8
    confidence: Optional[np.ndarray]
    preheader_b4: np.ndarray       # (N,) — identifica o modelo (>127 => OT128)
    azimuth_state: np.ndarray      # (N, 2) uint8
    operational_state: np.ndarray  # (N,) uint8
    return_mode: np.ndarray        # (N,) uint8
    motor_rpm: np.ndarray          # (N,) uint16
    datetime: np.ndarray           # (N, 6) uint8
    sensor_time_ns: np.ndarray     # (N,) int64, t0 do pacote
    factory_info: np.ndarray       # (N,) uint8 (esperado 0x42)
    udp_sequence: Optional[np.ndarray] = None
    lidar_state: Optional[np.ndarray] = None
    fault_code: Optional[np.ndarray] = None
    imu: Optional[dict] = None

    @property
    def n(self) -> int:
        return self.azimuth_raw.shape[0]


def parse_fields(raw: np.ndarray, layout: P.Layout) -> PacketFields:
    L = layout
    blocks = np.stack(
        [raw[:, L.body + b * L.block_stride + 2: L.body + b * L.block_stride + 2 + P.LASER_NUM * L.unit_size]
         for b in range(P.BLOCK_NUM)], axis=1).reshape(raw.shape[0], P.BLOCK_NUM, P.LASER_NUM, L.unit_size)
    dist = blocks[..., 0].astype(np.uint16) | (blocks[..., 1].astype(np.uint16) << 8)
    refl = blocks[..., 2].copy()
    conf = blocks[..., 3].copy() if L.has_confidence else None
    az = np.stack([_u16(raw, L.body + b * L.block_stride) for b in range(P.BLOCK_NUM)], axis=1)

    t = L.tail
    az_state_word = _u16(raw, t + P.TAIL_AZIMUTH_STATE)
    az_state = np.stack([(az_state_word >> (14 - 2 * b)) & 0x3 for b in range(P.BLOCK_NUM)], axis=1).astype(np.uint8)
    dt = raw[:, t + P.TAIL_DATETIME: t + P.TAIL_DATETIME + 6]
    frac = _u32(raw, t + P.TAIL_UTC_FRACTION_US)

    f = PacketFields(
        layout=L, azimuth_raw=az, distance_raw=dist, reflectivity=refl, confidence=conf,
        preheader_b4=raw[:, 4].copy(), azimuth_state=az_state,
        operational_state=raw[:, t + P.TAIL_OPERATIONAL_STATE].copy(),
        return_mode=raw[:, t + P.TAIL_RETURN_MODE].copy(),
        motor_rpm=_u16(raw, t + P.TAIL_MOTOR_SPEED),
        datetime=dt.copy(), sensor_time_ns=_utc_to_ns(dt, frac),
        factory_info=raw[:, t + P.TAIL_FACTORY_INFO].copy(),
    )
    if L.udp_sequence is not None:
        f.udp_sequence = _u32(raw, L.udp_sequence)
    if L.functional_safety is not None:
        fs = L.functional_safety
        f.lidar_state = (raw[:, fs + 1] >> 5) & 0x7
        f.fault_code = _u16(raw, fs + 3)
    if L.imu is not None:
        o = L.imu
        acc_unit_g = _u16(raw, o + 2).astype(np.float64) * 1e-6        # 244 -> 0,244 mg
        gyro_unit_dps = _u16(raw, o + 4).astype(np.float64) * 1e-5     # 1750 -> 17,5 mdps
        f.imu = {
            "temperature_c": _i16(raw, o).astype(np.float64) / 100.0,
            "timestamp_us": _u32(raw, o + 6).astype(np.int64) * 25,
            "acc_g": np.stack([_i16(raw, o + 10 + 2 * k) * acc_unit_g for k in range(3)], axis=1),
            "gyro_dps": np.stack([_i16(raw, o + 16 + 2 * k) * gyro_unit_dps for k in range(3)], axis=1),
        }
    return f


def check_crcs(raw: np.ndarray, layout: P.Layout) -> dict[str, np.ndarray]:
    """Confere os três CRCs do pacote (Body, Functional Safety e cauda).

    Body e cauda: CRC-32/MPEG-2, como no manual. Functional Safety (Lidar State..Channel Health):
    depende do firmware — sensor 1.4.1t28 (unidade do laboratório, 2026) usa MPEG-2 como o manual;
    a unidade dos dados de teste do Nebula (2024) usa CRC-32/ISO-HDLC (zlib). Aceitamos ambos e
    informamos qual conferiu.
    """
    L = layout
    res = {}
    body = raw[:, L.body:L.body_crc]
    res["body"] = crc32_mpeg2_rows(body) == _u32(raw, L.body_crc)
    if L.functional_safety is not None:
        fs = L.functional_safety
        seg = raw[:, fs + 1: fs + 13]
        stored = _u32(raw, fs + 13)
        mpeg = crc32_mpeg2_rows(seg) == stored
        iso = np.fromiter((zlib.crc32(r.tobytes()) for r in seg), dtype=np.uint32, count=raw.shape[0]) == stored
        res["functional_safety"] = mpeg | iso
        res["functional_safety_mpeg2"] = mpeg
        res["functional_safety_iso_hdlc"] = iso
    res["tail"] = crc32_mpeg2_rows(raw[:, L.tail:L.tail_crc]) == _u32(raw, L.tail_crc)
    return res


# ----------------------------------------------------------------------------------------
# Conversão para pontos
# ----------------------------------------------------------------------------------------

@dataclass
class DecodeConfig:
    angles: AngleCorrection
    firetimes: Optional[Firetimes] = None     # None => sem correção de firetime (como o Nebula)
    min_range: float = 0.3                    # m (alcance instrumentado: 0,3 a 230 m)
    max_range: float = 230.0
    dual_return_threshold: Optional[float] = None  # m; filtro de duplicatas do Nebula (0,1)
    keep_invalid: bool = False


POINT_FIELDS = ("x", "y", "z", "intensity", "ring", "return_index", "timestamp_ns",
                "distance", "azimuth", "elevation", "packet_index", "unwrapped_azimuth")


@dataclass
class Points:
    """Nuvem em formato colunar (arrays 1-D do mesmo tamanho)."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    intensity: np.ndarray        # refletividade 0..255 (mapeamento linear: % de refletividade)
    ring: np.ndarray             # canal 0..127 (canal do manual = ring + 1, de cima para baixo)
    return_index: np.ndarray     # 0 = primeiro bloco do grupo, 1 = segundo (dual return)
    timestamp_ns: np.ndarray     # tempo absoluto do disparo (relógio do sensor)
    distance: np.ndarray
    azimuth: np.ndarray          # graus, já corrigido
    elevation: np.ndarray
    packet_index: np.ndarray
    unwrapped_azimuth: np.ndarray  # graus, contínuo ao longo do fluxo (para cortar quadros)
    confidence: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def xyz(self) -> np.ndarray:
        return np.stack([self.x, self.y, self.z], axis=1)

    def select(self, mask_or_idx) -> "Points":
        kw = {k: getattr(self, k)[mask_or_idx] for k in POINT_FIELDS}
        conf = None if self.confidence is None else self.confidence[mask_or_idx]
        return Points(**kw, confidence=conf, meta=dict(self.meta))


def rotation_sign(azimuth_raw: np.ndarray) -> int:
    """+1 se o azimute cresce com o tempo (padrão do OT128: horário visto de cima)."""
    a = azimuth_raw.reshape(-1).astype(np.int64)
    d = (np.diff(a) + 18000) % 36000 - 18000
    d = d[d != 0]
    if d.size == 0:
        return 1
    return 1 if np.median(d) > 0 else -1


def unwrap_block_azimuth(azimuth_raw: np.ndarray) -> np.ndarray:
    """Azimute contínuo (graus) de cada bloco, na ordem do fluxo (N, 2)."""
    a = azimuth_raw.reshape(-1).astype(np.int64)
    d = (np.diff(a) + 18000) % 36000 - 18000
    u = np.concatenate([[a[0]], a[0] + np.cumsum(d)]).astype(np.float64) / 100.0
    return u.reshape(azimuth_raw.shape)


def fields_to_points(f: PacketFields, cfg: DecodeConfig, block_unwrapped: Optional[np.ndarray] = None,
                     sign: Optional[int] = None) -> Points:
    """Converte campos em pontos. `block_unwrapped` (N,2) permite manter o azimute contínuo entre janelas
    decodificadas separadamente (ver ot128.stream.FrameStream)."""
    n = f.n
    sign = rotation_sign(f.azimuth_raw) if sign is None else sign
    dist = f.distance_raw.astype(np.float32) * np.float32(P.DIS_UNIT_M)          # (N,2,128)
    valid = (f.distance_raw > 0) & (dist >= cfg.min_range) & (dist <= cfg.max_range)

    is_dual = np.isin(f.return_mode, list(P.DUAL_RETURN_MODES))
    if cfg.dual_return_threshold is not None and is_dual.any():
        # Mesmo critério do Nebula: no grupo dual, descarta o 1º retorno se for idêntico
        # ou estiver a menos de `threshold` metros do 2º.
        d0, d1 = dist[:, 0, :], dist[:, 1, :]
        identical = (f.distance_raw[:, 0, :] == f.distance_raw[:, 1, :]) & (f.reflectivity[:, 0, :] == f.reflectivity[:, 1, :])
        drop0 = (np.abs(d0 - d1) < cfg.dual_return_threshold) | identical
        valid[:, 0, :] &= ~(drop0 & is_dual[:, None])

    # Atraso de disparo (µs) por pacote/bloco/canal; NaN => canal não dispara nesse estado.
    if cfg.firetimes is not None:
        op = np.repeat(f.operational_state[:, None], P.BLOCK_NUM, axis=1)
        ft_us = cfg.firetimes.lookup_us(op, f.azimuth_state)
        ft_us = np.nan_to_num(ft_us, nan=0.0)
    else:
        ft_us = np.zeros((n, P.BLOCK_NUM, P.LASER_NUM))
    deg_per_us = f.motor_rpm.astype(np.float64) * 6.0 * 1e-6                     # RPM -> °/µs
    ft_deg = sign * ft_us * deg_per_us[:, None, None]

    az_offsets = cfg.angles.azimuth_deg[None, None, :] + ft_deg                  # (N,2,128)
    block_az = f.azimuth_raw.astype(np.float64) / 100.0
    az = np.mod(block_az[:, :, None] + az_offsets, 360.0)
    base = unwrap_block_azimuth(f.azimuth_raw) if block_unwrapped is None else block_unwrapped
    unwrapped = base[:, :, None] + az_offsets
    el = np.broadcast_to(cfg.angles.elevation_deg[None, None, :], az.shape)

    az_r, el_r = np.deg2rad(az), np.deg2rad(el)
    xy = dist * np.cos(el_r)
    x = (xy * np.sin(az_r)).astype(np.float32)
    y = (xy * np.cos(az_r)).astype(np.float32)
    z = (dist * np.sin(el_r)).astype(np.float32)

    # Início de cada bloco (apêndice B.3): em single return o bloco 1 começa 27,778 µs antes
    # (alta resolução) ou 55,556 µs antes (modo padrão); em dual return ambos em t0.
    block_off = np.zeros((n, P.BLOCK_NUM), dtype=np.int64)
    single = ~is_dual
    block_off[single, 0] = np.where(f.operational_state[single] == 0,
                                    P.BLOCK1_OFFSET_HIGHRES_NS, P.BLOCK1_OFFSET_STANDARD_NS)
    ts = (f.sensor_time_ns[:, None, None] + block_off[:, :, None]
          + np.rint(ft_us * 1000.0).astype(np.int64))

    ring = np.broadcast_to(np.arange(P.LASER_NUM, dtype=np.uint16)[None, None, :], az.shape)
    ret_idx = np.broadcast_to(np.arange(P.BLOCK_NUM, dtype=np.uint8)[None, :, None], az.shape)
    pkt = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None, None], az.shape)

    m = np.ones_like(valid) if cfg.keep_invalid else valid
    pts = Points(
        x=x[m], y=y[m], z=z[m], intensity=f.reflectivity[m], ring=ring[m], return_index=ret_idx[m],
        timestamp_ns=ts[m], distance=dist[m], azimuth=az[m].astype(np.float32),
        elevation=el[m].astype(np.float32), packet_index=pkt[m], unwrapped_azimuth=unwrapped[m],
        confidence=None if f.confidence is None else f.confidence[m],
        meta={"rotation_sign": sign, "firetime_corrected": cfg.firetimes is not None,
              "angle_source": cfg.angles.source},
    )
    return pts


# ----------------------------------------------------------------------------------------
# Quadros (frames)
# ----------------------------------------------------------------------------------------

@dataclass
class Frame:
    points: Points
    frame_id: int
    complete: bool
    start_time_ns: int


def split_frames(points: Points, cut_deg: float = 0.0, sign: int = 1) -> list[Frame]:
    """Divide pontos em quadros de 360° com corte espacial no azimute `cut_deg`.

    Cada ponto vai para o quadro do seu azimute corrigido (corte "nítido", como o Nebula).
    O primeiro e o último quadro do fluxo normalmente estão incompletos.
    """
    if len(points) == 0:
        return []
    v = sign * points.unwrapped_azimuth
    fid = np.floor((v - sign * cut_deg) / 360.0).astype(np.int64)
    uniq = np.unique(fid)
    frames = []
    for k in uniq:
        idx = np.flatnonzero(fid == k)
        p = points.select(idx)
        frames.append(Frame(p, int(k - uniq[0]), complete=bool(uniq[0] < k < uniq[-1]),
                            start_time_ns=int(p.timestamp_ns.min())))
    return frames
