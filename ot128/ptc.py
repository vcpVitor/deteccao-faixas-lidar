"""Cliente PTC (Pandar TCP Commands) SOMENTE LEITURA e interpretação das respostas do OT128.

Protocolo (HesaiLidar_SDK_2.0 v2.0.12, ptc_1_0_parser.h): TCP 9347;
requisição = 0x47 0x74 <cmd> 0x00 <len u32 big-endian> <payload>;
resposta   = 0x47 0x74 <cmd> <código de retorno> <len u32 big-endian> <payload>.

O formato das respostas está no "TCP API Reference Manual" (não público). Os parsers abaixo seguem o
SDK (que usa o layout do XT32M para 0x09) e foram conferidos com respostas reais da unidade:
campos marcados com "?" são interpretações não confirmadas por documentação.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass

READ_ONLY_COMMANDS = {
    0x05: "angle correction",
    0x06: "PTP diagnostics",
    0x07: "inventory",
    0x09: "lidar status",
    0x3A: "PTP lock offset",
    0xA8: "channel config",
    0xA9: "firetimes",
}


@dataclass
class PtcResponse:
    cmd: int
    return_code: int
    payload: bytes


class PtcClient:
    """Cliente mínimo; recusa qualquer comando fora da lista somente-leitura."""

    def __init__(self, host: str = "192.168.1.201", port: int = 9347, timeout: float = 3.0):
        self.host, self.port, self.timeout = host, port, timeout

    def query(self, cmd: int, payload: bytes = b"") -> PtcResponse:
        if cmd not in READ_ONLY_COMMANDS:
            raise PermissionError(f"comando 0x{cmd:02X} não é somente leitura; bloqueado por segurança")
        with socket.create_connection((self.host, self.port), timeout=self.timeout) as s:
            s.sendall(struct.pack(">BBBBI", 0x47, 0x74, cmd, 0, len(payload)) + payload)
            hdr = _recv_exact(s, 8)
            if hdr[:2] != b"\x47\x74":
                raise ValueError(f"cabeçalho PTC inválido: {hdr.hex()}")
            n = struct.unpack(">I", hdr[4:8])[0]
            return PtcResponse(hdr[2], hdr[3], _recv_exact(s, n) if n else b"")


def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("conexão fechada pelo LiDAR")
        buf += chunk
    return bytes(buf)


def _cstr(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("ascii", "replace").strip()


def parse_inventory(p: bytes) -> dict:
    """0x07. Layout conferido com a resposta real de 228 bytes (strings ASCII terminadas em zero)."""
    out = {
        "serial_number": _cstr(p[0:18]),
        "date_of_manufacture": _cstr(p[18:34]),
        "mac": ":".join(f"{x:02X}" for x in p[34:40]),
        "software_version": _cstr(p[40:56]),
        "hardware_version": _cstr(p[56:72]),
        "controller_fw_version": _cstr(p[72:88]),
        "sensor_fw_version": _cstr(p[88:104]),
    }
    if len(p) >= 109:
        out["angle_offset_raw?"] = struct.unpack(">H", p[104:106])[0]
        out["model_code?"] = p[106]
        out["motor_type?"] = p[107]
        out["num_lasers"] = p[108]
    if len(p) > 109:
        out["part_number?"] = _cstr(p[109:149])
    return out


def parse_status(p: bytes) -> dict:
    """0x09. Primeiros 49 bytes como no SDK (PtcClient::GetLidarStatus); restante é interpretação."""
    up, rpm = struct.unpack(">IH", p[0:6])
    temps = [v / 100.0 for v in struct.unpack(">8I", p[6:38])]
    names = ["bottom_board_T1", "bottom_board_T2", "laser_emitter_RT_L1", "laser_emitter_RT_L2",
             "laser_receiver_RT_R", "laser_receiver_RT2", "top_board_RT3", "top_board_RT4"]
    gps_pps, gps_nmea = p[38], p[39]
    startups, total_op = struct.unpack(">II", p[40:48])
    out = {
        "system_uptime_s": up,
        "motor_speed_rpm": rpm,
        "temperatures_c": dict(zip(names, temps)),
        "gps_pps_lock": gps_pps,
        "gps_nmea_status": gps_nmea,
        "startup_times": startups,
        "total_operation_time_raw (unidade não documentada; minutos?)": total_op,
        "ptp_status_raw": p[48],
    }
    if len(p) >= 53:
        out["extra_u32_after_ptp (umidade em 0,1 %RH?)"] = struct.unpack(">I", p[49:53])[0]
    if len(p) > 53:
        out["trailing_bytes"] = p[53:].hex()
    return out


def parse_angle_correction(p: bytes) -> str:
    """0x05 no OT128 devolve o CSV em texto ("Channel,Elevation,Azimuth" + 128 linhas)."""
    return p.decode("ascii", "replace")


def parse_ptc_log_line(line: str) -> PtcResponse | None:
    """Lê as linhas 'PTC|hora|cmd|ret|len|hex' geradas por scripts/windows/ptc-query.ps1."""
    parts = line.strip().split("|")
    if len(parts) != 6 or parts[0] != "PTC":
        return None
    return PtcResponse(int(parts[2], 16), int(parts[3]), bytes.fromhex(parts[5]))
