"""Leitura/escrita de PCAP sem libpcap e sem privilégios de root.

- PcapWriter grava payloads UDP recebidos por um socket comum, sintetizando cabeçalhos
  Ethernet/IPv4/UDP. O arquivo resultante abre no Wireshark, no PandarView 2 e no
  HesaiLidar_SDK_2.0 (pcap_source), o que torna qualquer captura reproduzível.
- iter_udp() lê pcap (µs/ns, ambos endians) e pcapng (gerado pelo Wireshark), com
  enlaces Ethernet (com/sem VLAN), Linux cooked (SLL/SLL2) e IP cru.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Optional

LINKTYPE_ETHERNET = 1
LINKTYPE_RAW = 101
LINKTYPE_LINUX_SLL = 113
LINKTYPE_LINUX_SLL2 = 276
LINKTYPE_IPV4 = 228


@dataclass
class UdpRecord:
    ts_ns: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    payload: bytes


def _ip_checksum(hdr: bytes) -> int:
    s = sum(struct.unpack("!10H", hdr))
    s = (s & 0xFFFF) + (s >> 16)
    s = (s & 0xFFFF) + (s >> 16)
    return (~s) & 0xFFFF


class PcapWriter:
    """Grava PCAP clássico (resolução de µs, LINKTYPE_ETHERNET)."""

    def __init__(self, path: str | Path, snaplen: int = 65535):
        self.path = Path(path)
        self.f: BinaryIO = open(self.path, "wb", buffering=4 << 20)
        self.f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, snaplen, LINKTYPE_ETHERNET))
        self.count = 0
        self._hdr_cache: dict = {}

    def _header(self, src_ip: str, dst_ip: str, src_port: int, dst_port: int, n: int, src_mac: bytes) -> bytes:
        """Cabeçalho Ethernet+IPv4+UDP (42 B). Constante para pacotes de mesmo tamanho/origem → cacheado."""
        key = (src_ip, dst_ip, src_port, dst_port, n, src_mac)
        h = self._hdr_cache.get(key)
        if h is None:
            dst_mac = b"\xff" * 6 if dst_ip == "255.255.255.255" else b"\x00\x00\x00\x00\x00\x01"
            udp = struct.pack("!HHHH", src_port, dst_port, 8 + n, 0)
            ip_wo = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 28 + n, 0, 0x4000, 64, 17, 0,
                                socket.inet_aton(src_ip), socket.inet_aton(dst_ip))
            ip = ip_wo[:10] + struct.pack("!H", _ip_checksum(ip_wo)) + ip_wo[12:]
            h = self._hdr_cache[key] = dst_mac + src_mac + b"\x08\x00" + ip + udp
        return h

    def write_udp(self, payload: bytes, ts_ns: int, src_ip: str = "192.168.1.201",
                  dst_ip: str = "255.255.255.255", src_port: int = 10000, dst_port: int = 2368,
                  src_mac: bytes = b"\x00\x0a\x35\x00\x1e\x53") -> None:
        hdr = self._header(src_ip, dst_ip, src_port, dst_port, len(payload), src_mac)
        sec, ns = divmod(int(ts_ns), 1_000_000_000)
        caplen = 42 + len(payload)
        self.f.write(b"".join((struct.pack("<IIII", sec, ns // 1000, caplen, caplen), hdr, payload)))
        self.count += 1

    def close(self) -> None:
        self.f.close()

    def __enter__(self) -> "PcapWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _parse_link(linktype: int, data: bytes) -> Optional[bytes]:
    """Retorna o pacote IPv4 contido no quadro de enlace (ou None)."""
    if linktype == LINKTYPE_ETHERNET:
        if len(data) < 14:
            return None
        etype = struct.unpack_from("!H", data, 12)[0]
        off = 14
        while etype in (0x8100, 0x88A8) and len(data) >= off + 4:   # VLAN (802.1Q/QinQ)
            etype = struct.unpack_from("!H", data, off + 2)[0]
            off += 4
        return data[off:] if etype == 0x0800 else None
    if linktype == LINKTYPE_LINUX_SLL:
        return data[16:] if len(data) >= 16 and struct.unpack_from("!H", data, 14)[0] == 0x0800 else None
    if linktype == LINKTYPE_LINUX_SLL2:
        return data[20:] if len(data) >= 20 and struct.unpack_from("!H", data, 0)[0] == 0x0800 else None
    if linktype in (LINKTYPE_RAW, LINKTYPE_IPV4):
        return data if data and (data[0] >> 4) == 4 else None
    return None


def _parse_ipv4_udp(ip: bytes, ts_ns: int) -> Optional[UdpRecord]:
    if len(ip) < 20 or (ip[0] >> 4) != 4 or ip[9] != 17:
        return None
    ihl = (ip[0] & 0x0F) * 4
    frag = struct.unpack_from("!H", ip, 6)[0]
    if frag & 0x1FFF or frag & 0x2000:       # fragmentos não são tratados (o LiDAR não fragmenta)
        return None
    total = struct.unpack_from("!H", ip, 2)[0]
    udp = ip[ihl:total] if total >= ihl + 8 else ip[ihl:]
    if len(udp) < 8:
        return None
    sport, dport, ulen = struct.unpack_from("!HHH", udp, 0)
    payload = udp[8:ulen] if 8 <= ulen <= len(udp) else udp[8:]
    return UdpRecord(ts_ns, socket.inet_ntoa(ip[12:16]), socket.inet_ntoa(ip[16:20]), sport, dport, payload)


def _iter_pcap(f: BinaryIO, magic: bytes) -> Iterator[tuple[int, int, bytes]]:
    endian = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
    nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
    hdr = f.read(20)
    linktype = struct.unpack(endian + "HHiIII", hdr)[5] & 0x0FFFFFFF
    while True:
        rh = f.read(16)
        if len(rh) < 16:
            return
        sec, sub, incl, _orig = struct.unpack(endian + "IIII", rh)
        data = f.read(incl)
        if len(data) < incl:
            return
        yield sec * 1_000_000_000 + (sub if nano else sub * 1000), linktype, data


def _iter_pcapng(f: BinaryIO, first: bytes) -> Iterator[tuple[int, int, bytes]]:
    endian = "<"
    ifaces: list[tuple[int, int]] = []   # (linktype, unidades de tempo por segundo)
    buf = first + f.read(4)
    while True:
        if len(buf) < 8:
            hdr = buf + f.read(8 - len(buf))
            if len(hdr) < 8:
                return
        else:
            hdr = buf[:8]
        buf = b""
        btype = struct.unpack(endian + "I", hdr[:4])[0]
        if btype == 0x0A0D0D0A:   # Section Header: define o endianness
            bom = f.read(4)
            endian = "<" if bom == b"\x4d\x3c\x2b\x1a" else ">"
            blen = struct.unpack(endian + "I", hdr[4:8])[0]
            f.read(blen - 12)
            ifaces = []
            continue
        blen = struct.unpack(endian + "I", hdr[4:8])[0]
        body = f.read(blen - 8)
        if len(body) < blen - 8:
            return
        if btype == 1:            # Interface Description
            linktype = struct.unpack_from(endian + "H", body, 0)[0]
            tsres = 1_000_000
            opts = body[8:-4]
            i = 0
            while i + 4 <= len(opts):
                code, olen = struct.unpack_from(endian + "HH", opts, i)
                if code == 0:
                    break
                if code == 9 and olen >= 1:  # if_tsresol
                    v = opts[i + 4]
                    tsres = 2 ** (v & 0x7F) if v & 0x80 else 10 ** v
                i += 4 + ((olen + 3) & ~3)
            ifaces.append((linktype, tsres))
        elif btype == 6:          # Enhanced Packet
            iface, th, tl, cap = struct.unpack_from(endian + "IIII", body, 0)
            linktype, tsres = ifaces[iface] if iface < len(ifaces) else (LINKTYPE_ETHERNET, 1_000_000)
            ts = (th << 32) | tl
            yield ts * 1_000_000_000 // tsres, linktype, body[20:20 + cap]
        elif btype == 3:          # Simple Packet
            linktype, _ = ifaces[0] if ifaces else (LINKTYPE_ETHERNET, 1_000_000)
            plen = struct.unpack_from(endian + "I", body, 0)[0]
            yield 0, linktype, body[4:4 + plen]


def iter_udp(path: str | Path, dst_port: Optional[int] = None) -> Iterator[UdpRecord]:
    """Itera sobre os datagramas UDP/IPv4 de um pcap/pcapng (opcionalmente filtrando a porta)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4", b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d"):
            it = _iter_pcap(f, magic)
        elif magic == b"\x0a\x0d\x0d\x0a":
            it = _iter_pcapng(f, magic)
        else:
            raise ValueError(f"{path}: não é pcap/pcapng (magic {magic.hex()})")
        for ts, linktype, data in it:
            ip = _parse_link(linktype, data)
            if ip is None:
                continue
            rec = _parse_ipv4_udp(ip, ts)
            if rec is not None and (dst_port is None or rec.dst_port == dst_port):
                yield rec
