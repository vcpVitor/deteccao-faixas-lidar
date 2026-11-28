"""Layout do pacote de nuvem de pontos do Hesai OT128 (protocolo UDP v1.4).

Fontes:
  - OT128 User Manual, doc O01-en-260810, seção 3 (Data structure) e apêndice B.
  - HesaiLidar_SDK_2.0 v2.0.12, libhesai/UdpProtocol/udp_protocol_v1_4.h (mesmo layout).

Todos os campos multibyte são little-endian, exceto o cabeçalho Ethernet/IP/UDP.
Tamanho padrão do payload UDP: 861 bytes (1117 com o campo Confidence ativo).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

# --- Rede (manual, seções 2.4 e 4.1) ---
DEFAULT_LIDAR_IP = "192.168.1.201"
DEFAULT_DEST_IP = "255.255.255.255"   # broadcast é o padrão de fábrica
DEFAULT_UDP_PORT = 2368               # nuvem de pontos
DEFAULT_PTC_PORT = 9347               # comandos PTC (TCP), conforme SDK/driver ROS
WIRE_PACKET_BYTES = 907               # 42 (Eth/IP/UDP) + 861 + 4 (FCS)

# --- Pré-cabeçalho e cabeçalho ---
SOP = b"\xee\xff"
PROTOCOL_MAJOR = 1
PROTOCOL_MINOR = 4
PRE_HEADER_SIZE = 6
HEADER_SIZE = 6
LASER_NUM = 128
BLOCK_NUM = 2
DIS_UNIT_M = 0.004                    # Dis Unit fixo = 4 mm

# Bits do campo Flags (header byte 5). Nomes seguem o SDK; o manual chama o bit 5 de
# "Discrete Noise Points" (exibido como WeightFactor no PandarView 2).
FLAG_UDP_SEQUENCE = 0x01
FLAG_IMU = 0x02
FLAG_FUNCTIONAL_SAFETY = 0x04
FLAG_DIGITAL_SIGNATURE = 0x08
FLAG_CONFIDENCE = 0x10
FLAG_WEIGHT_FACTOR = 0x20
FLAG_ENV_LIGHT = 0x40

FUNCTIONAL_SAFETY_SIZE = 17
TAIL_BASE_SIZE = 26                   # do Reserved até Factory Information
UDP_SEQUENCE_SIZE = 4
IMU_SIZE = 22
CRC_SIZE = 4
SIGNATURE_SIZE = 32

# Offsets dentro da parte fixa da cauda (relativos ao início da cauda)
TAIL_AZIMUTH_STATE = 9                # uint16: [15:14] bloco 1, [13:12] bloco 2
TAIL_OPERATIONAL_STATE = 11           # 0 alta resolução, 1 shutdown, 2 padrão
TAIL_RETURN_MODE = 12
TAIL_MOTOR_SPEED = 13                 # uint16, RPM
TAIL_DATETIME = 15                    # 6 bytes: ano-1900, mês, dia, hora, min, s
TAIL_UTC_FRACTION_US = 21             # uint32, microssegundos
TAIL_FACTORY_INFO = 25                # fixo 0x42

RETURN_MODES = {
    0x33: "First",
    0x37: "Strongest",
    0x38: "Last",
    0x39: "Last+Strongest",
    0x3B: "Last+First",
    0x3C: "First+Strongest",
}
DUAL_RETURN_MODES = {0x39, 0x3B, 0x3C}

OPERATIONAL_STATES = {0: "High Resolution", 1: "Shutdown", 2: "Standard"}

LIDAR_STATES = {
    0: "Initialization",
    1: "Normal",
    2: "Warning",
    3: "Pre-Performance Degradation",
    4: "Performance Degradation",
    5: "Pre-Shutdown",
    6: "Shutdown or Output Untrusted",
    7: "Standby",
}

# Deslocamento do início do bloco 1 em relação a t0 em single return (apêndice B.3).
BLOCK1_OFFSET_HIGHRES_NS = -27_778
BLOCK1_OFFSET_STANDARD_NS = -55_556


@dataclass(frozen=True)
class Layout:
    """Offsets (em bytes, a partir do início do payload UDP) para um valor de Flags."""

    flags: int
    unit_size: int
    size: int
    body: int
    block_stride: int
    body_crc: int
    functional_safety: Optional[int]
    tail: int
    udp_sequence: Optional[int]
    imu: Optional[int]
    tail_crc: int
    signature: Optional[int]

    @property
    def has_confidence(self) -> bool:
        return bool(self.flags & FLAG_CONFIDENCE)


@lru_cache(maxsize=64)
def layout_for_flags(flags: int, laser_num: int = LASER_NUM, block_num: int = BLOCK_NUM) -> Layout:
    """Calcula o layout do pacote a partir do campo Flags (como HS_LIDAR_HEADER_ME_V4::packetSize)."""
    unit = 3 + bool(flags & FLAG_CONFIDENCE) + bool(flags & FLAG_WEIGHT_FACTOR) + bool(flags & FLAG_ENV_LIGHT)
    body = PRE_HEADER_SIZE + HEADER_SIZE
    stride = 2 + laser_num * unit
    body_crc = body + block_num * stride
    pos = body_crc + CRC_SIZE
    fs = None
    if flags & FLAG_FUNCTIONAL_SAFETY:
        fs, pos = pos, pos + FUNCTIONAL_SAFETY_SIZE
    tail, pos = pos, pos + TAIL_BASE_SIZE
    seq = None
    if flags & FLAG_UDP_SEQUENCE:
        seq, pos = pos, pos + UDP_SEQUENCE_SIZE
    imu = None
    if flags & FLAG_IMU:
        imu, pos = pos, pos + IMU_SIZE
    tail_crc, pos = pos, pos + CRC_SIZE
    sig = None
    if flags & FLAG_DIGITAL_SIGNATURE:
        sig, pos = pos, pos + SIGNATURE_SIZE
    return Layout(flags, unit, pos, body, stride, body_crc, fs, tail, seq, imu, tail_crc, sig)


def is_ot128_payload(payload: bytes) -> bool:
    """Teste rápido: SOP 0xEEFF, versão 1.4, 128 canais, 2 blocos, tamanho coerente com Flags.

    O SDK diferencia a família pelo byte 4 do pré-cabeçalho: 128..136 identifica
    OT128; valores menores são Pandar128 e valores >= 137 são JT128.
    """
    if len(payload) < PRE_HEADER_SIZE + HEADER_SIZE or payload[:2] != SOP:
        return False
    if payload[2] != PROTOCOL_MAJOR or payload[3] != PROTOCOL_MINOR:
        return False
    if model_from_preheader(payload) != "OT128":
        return False
    if payload[6] != LASER_NUM or payload[7] != BLOCK_NUM:
        return False
    return layout_for_flags(payload[11]).size == len(payload)


def model_from_preheader(payload: bytes) -> str:
    """Mesma regra do SDK (udp_parser.h): byte 4 >= 137 JT128, > 127 OT128, senão Pandar128."""
    b = payload[4]
    if b >= 137:
        return "JT128"
    if b > 127:
        return "OT128"
    return "Pandar128"
