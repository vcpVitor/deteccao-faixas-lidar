#!/usr/bin/env python3
"""Simula o OT128 na rede: reenvia por UDP os pacotes de um PCAP, no ritmo original.

Serve para testar recepção, repasse (windows/ot128_relay.py) e drivers sem o sensor ligado.
Os payloads saem byte a byte iguais aos do PCAP. A cada volta do PCAP a sequência UDP do
sensor recomeça, e os receptores contam isso em ``seq_reordered_or_reset``.

Exemplos:
  .venv/bin/python scripts/ot128_replay.py data/raw/captura.pcap --host 127.0.0.1
  C:\\ot128\\venv-zed\\Scripts\\python.exe ...\\scripts\\ot128_replay.py C:\\ot128\\ot128\\teste.pcap --loops 3 --json r.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ot128.pcap import iter_udp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcap")
    ap.add_argument("--host", default="127.0.0.1", help="destino (use 255.255.255.255 só numa rede isolada)")
    ap.add_argument("--port", type=int, default=2368)
    ap.add_argument("--src-port", type=int, default=2368, help="só filtra o PCAP: pacotes com esta porta de destino")
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--speed", type=float, default=1.0, help="2.0 = duas vezes mais rápido que o original")
    ap.add_argument("--json", help="salva o resumo em JSON")
    a = ap.parse_args()

    recs = [(r.ts_ns, r.payload) for r in iter_udp(a.pcap, dst_port=a.src_port)]
    if not recs:
        print(f"Nenhum pacote UDP para a porta {a.src_port} em {a.pcap}.")
        return 2
    t_first = recs[0][0]
    offsets = [(ts - t_first) / 1e9 / a.speed for ts, _ in recs]
    span = offsets[-1] + (offsets[-1] / max(1, len(recs) - 1))     # duração de uma volta
    digest = hashlib.sha256()
    for _, p in recs:
        digest.update(p)

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32 << 20)
    if a.host == "255.255.255.255":
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    dest = (a.host, a.port)
    sent = errors = 0
    max_late = 0.0
    t0 = time.perf_counter()
    for loop in range(a.loops):
        base = t0 + loop * span
        for off, (_, payload) in zip(offsets, recs):
            target = base + off
            now = time.perf_counter()
            while now < target:                 # espera ativa: sleep() no Windows tem passo de ~1-15 ms
                now = time.perf_counter()
            max_late = max(max_late, now - target)
            try:
                s.sendto(payload, dest)
                sent += 1
            except OSError:
                errors += 1
    wall = time.perf_counter() - t0
    out = {
        "pcap": a.pcap,
        "dest": f"{a.host}:{a.port}",
        "packets_per_loop": len(recs),
        "loops": a.loops,
        "sent": sent,
        "send_errors": errors,
        "seconds": round(wall, 3),
        "pps": round(sent / wall, 1),
        "max_lateness_ms": round(max_late * 1e3, 3),
        "payload_sha256_per_loop": digest.hexdigest(),
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
