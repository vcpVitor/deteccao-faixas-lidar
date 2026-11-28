#!/usr/bin/env python3
"""Cria amostras pequenas (para exemplos e testes) a partir de uma captura maior.

Uso: .venv/bin/python scripts/make_samples.py data/raw/<captura>.pcap [--seconds 2]
Saída: data/samples/ot128_lab_2s.pcap (fora do git; ~66 MB por segundo em dual return)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ot128.pcap import PcapWriter, iter_udp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pcap")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--out", default="data/samples/ot128_lab_2s.pcap")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = None
    n = 0
    with PcapWriter(a.out) as w:
        for r in iter_udp(a.pcap, dst_port=2368):
            t0 = t0 or r.ts_ns
            if r.ts_ns - t0 > a.seconds * 1e9:
                break
            w.write_udp(r.payload, r.ts_ns, src_ip=r.src_ip, dst_ip=r.dst_ip, src_port=r.src_port, dst_port=r.dst_port)
            n += 1
    print(f"{a.out}: {n} pacotes ({a.seconds} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
