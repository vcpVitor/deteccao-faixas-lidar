"""Recepção UDP ao vivo do OT128 com estatísticas, gravação em PCAP e montagem de quadros.

Não exige root: usa um socket UDP comum (porta 2368) e grava PCAP com cabeçalhos sintetizados
(ot128.pcap.PcapWriter), com o timestamp de recepção do host (CLOCK_REALTIME; no Windows,
GetSystemTimePreciseAsFileTime — ver ``host_time_ns``).
"""
from __future__ import annotations

import queue
import socket
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable, Optional

from . import protocol as P
from .pcap import PcapWriter


@dataclass
class RxStats:
    """Contadores acumulados da recepção."""

    packets: int = 0
    bytes: int = 0
    non_ot128: int = 0
    seq_gaps: int = 0
    seq_lost: int = 0
    seq_reordered: int = 0
    sizes: Counter = field(default_factory=Counter)
    sources: Counter = field(default_factory=Counter)
    return_modes: Counter = field(default_factory=Counter)
    op_states: Counter = field(default_factory=Counter)
    lidar_states: Counter = field(default_factory=Counter)
    fault_codes: Counter = field(default_factory=Counter)
    rpm_min: int = 1 << 30
    rpm_max: int = 0
    first_host_ns: int = 0
    last_host_ns: int = 0
    interrupted: bool = False           # Ctrl+C: o resumo e o PCAP continuam válidos
    last_seq: Optional[int] = None
    # (host_ns, sensor_ns) do último pacote: diferença indica sincronismo/relógio
    last_sensor_ns: int = 0
    interarrival_us: deque = field(default_factory=lambda: deque(maxlen=200_000))

    def summary(self) -> dict:
        dur = max(1e-9, (self.last_host_ns - self.first_host_ns) / 1e9)
        expected = self.packets + self.seq_lost
        return {
            "duration_s": round(dur, 3),
            "first_host_ns": self.first_host_ns,
            "last_host_ns": self.last_host_ns,
            "interrupted": self.interrupted,
            "packets": self.packets,
            "pps": round(self.packets / dur, 1),
            "mbps_payload": round(self.bytes * 8 / dur / 1e6, 2),
            "mbps_wire_est": round(self.packets * (self.bytes / max(1, self.packets) + 46) * 8 / dur / 1e6, 2),
            "loss_by_udp_sequence": self.seq_lost,
            "loss_ratio": round(self.seq_lost / expected, 6) if expected else 0.0,
            "seq_gaps": self.seq_gaps,
            "seq_reordered_or_reset": self.seq_reordered,
            "non_ot128_packets": self.non_ot128,
            "sizes": dict(self.sizes),
            "sources": {f"{ip}:{port}": n for (ip, port), n in self.sources.items()},
            "return_modes": {P.RETURN_MODES.get(k, hex(k)): v for k, v in self.return_modes.items()},
            "operational_states": {P.OPERATIONAL_STATES.get(k, k): v for k, v in self.op_states.items()},
            "lidar_states": {P.LIDAR_STATES.get(k, k): v for k, v in self.lidar_states.items()},
            "fault_codes": {hex(k): v for k, v in self.fault_codes.items()},
            "motor_rpm_range": [self.rpm_min, self.rpm_max] if self.packets else None,
        }


def _parse_light(payload: bytes, stats: RxStats) -> None:
    """Extrai, por pacote, só os campos de diagnóstico (barato o bastante para 36 kpps em Python)."""
    lay = P.layout_for_flags(payload[11])
    t = lay.tail
    stats.op_states[payload[t + P.TAIL_OPERATIONAL_STATE]] += 1
    stats.return_modes[payload[t + P.TAIL_RETURN_MODE]] += 1
    rpm = payload[t + P.TAIL_MOTOR_SPEED] | (payload[t + P.TAIL_MOTOR_SPEED + 1] << 8)
    stats.rpm_min, stats.rpm_max = min(stats.rpm_min, rpm), max(stats.rpm_max, rpm)
    if lay.functional_safety is not None:
        fs = lay.functional_safety
        stats.lidar_states[(payload[fs + 1] >> 5) & 0x7] += 1
        code = payload[fs + 3] | (payload[fs + 4] << 8)
        if code:
            stats.fault_codes[code] += 1
    if lay.udp_sequence is not None:
        o = lay.udp_sequence
        seq = int.from_bytes(payload[o:o + 4], "little")
        if stats.last_seq is not None:
            d = (seq - stats.last_seq) & 0xFFFFFFFF
            if d == 0 or d > 0x7FFFFFFF:
                stats.seq_reordered += 1
            elif d > 1:
                stats.seq_gaps += 1
                stats.seq_lost += d - 1
        stats.last_seq = seq


def open_socket(port: int = P.DEFAULT_UDP_PORT, bind_ip: str = "0.0.0.0", rcvbuf: int = 32 << 20,
                multicast_group: Optional[str] = None) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)   # limitado por net.core.rmem_max
    s.bind((bind_ip, port))
    if multicast_group:
        mreq = socket.inet_aton(multicast_group) + socket.inet_aton("0.0.0.0")
        s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
    return s


def _windows_precise_clock() -> Optional[Callable[[], int]]:
    """Relógio do sistema com resolução sub-µs no Windows (mesmo domínio do ``IMAGE`` da ZED).

    No Python < 3.13, ``time.time_ns()`` no Windows usa GetSystemTimeAsFileTime e anda em
    degraus de 1-15,6 ms (medido: 15,6 ms no PCAP de 13/10). GetSystemTimePreciseAsFileTime
    devolve a mesma época com resolução de 100 ns.
    """
    import ctypes

    try:
        precise = ctypes.windll.kernel32.GetSystemTimePreciseAsFileTime
    except AttributeError:
        return None
    filetime = ctypes.c_uint64()
    ref = ctypes.byref(filetime)
    epoch_offset = 116_444_736_000_000_000          # 1601-01-01 -> 1970-01-01, em 100 ns

    def now_ns() -> int:
        precise(ref)
        return (filetime.value - epoch_offset) * 100

    return now_ns


host_time_ns: Callable[[], int] = (
    (_windows_precise_clock() or time.time_ns) if sys.platform == "win32" else time.time_ns
)


def receive(duration_s: float, port: int = P.DEFAULT_UDP_PORT, pcap_path: Optional[str] = None,
            on_packet: Optional[Callable[[int, bytes], None]] = None, first_packet_timeout_s: float = 10.0,
            report_every_s: float = 0.0, report: Optional[Callable[[dict], None]] = None) -> RxStats:
    """Recebe por `duration_s` segundos (a contar do 1º pacote). Retorna as estatísticas."""
    stats = RxStats()
    sock = open_socket(port)
    sock.settimeout(first_packet_timeout_s)
    # A escrita do PCAP roda numa thread separada: se a thread de recepção esperar o disco,
    # o buffer do socket (8 MiB efetivos com rmem_max = 4 MiB) transborda — medido: 28,7% de
    # perda gravando na mesma thread, 0% com esta fila.
    writer = PcapWriter(pcap_path) if pcap_path else None
    wq: "queue.SimpleQueue" = queue.SimpleQueue()

    def _writer_loop() -> None:
        while True:                       # esvazia a fila em lotes
            batch = [wq.get()]
            try:
                while len(batch) < 4096:
                    batch.append(wq.get_nowait())
            except queue.Empty:
                pass
            for item in batch:
                if item is None:
                    return
                writer.write_udp(item[2], item[0], src_ip=item[1][0], src_port=item[1][1], dst_port=port)

    wthread = threading.Thread(target=_writer_loop, name="pcap-writer", daemon=True) if writer else None
    if wthread:
        wthread.start()
    buf = bytearray(2048)
    view = memoryview(buf)
    clock = host_time_ns
    deadline_clock = time.monotonic_ns
    try:
        deadline = None
        next_report = None
        last_ns = 0
        while True:
            if deadline is not None:
                remaining_ns = deadline - deadline_clock()
                if remaining_ns <= 0:
                    break
                # Keep the periodic wake-up used by the live receiver, but shorten the
                # final wait so a quiet sensor cannot hold us past the requested duration.
                sock.settimeout(min(1.0, remaining_ns / 1e9))
            try:
                n, (src_ip, src_port) = sock.recvfrom_into(buf)
            except socket.timeout:
                # Before the first packet this is the caller's startup timeout.  Once
                # capture has started, a quiet one-second interval is not its deadline.
                if deadline is None:
                    break
                continue
            now = clock()
            if deadline is None:
                deadline = deadline_clock() + int(duration_s * 1e9)
                next_report = now + int(report_every_s * 1e9) if report_every_s > 0 else None
                stats.first_host_ns = now
            payload = bytes(view[:n])
            stats.packets += 1
            stats.bytes += n
            stats.sizes[n] += 1
            stats.sources[(src_ip, src_port)] += 1
            stats.last_host_ns = now
            if last_ns:
                stats.interarrival_us.append((now - last_ns) / 1000.0)
            last_ns = now
            if P.is_ot128_payload(payload):
                _parse_light(payload, stats)
            else:
                stats.non_ot128 += 1
            if writer:
                wq.put((now, (src_ip, src_port), payload))
            if on_packet:
                on_packet(now, payload)
            if next_report and now >= next_report and report:
                report(stats.summary())
                next_report = now + int(report_every_s * 1e9)
            if deadline_clock() >= deadline:
                break
    except KeyboardInterrupt:
        stats.interrupted = True
    finally:
        sock.close()
        if writer:
            wq.put(None)
            wthread.join()
            writer.close()
    return stats
