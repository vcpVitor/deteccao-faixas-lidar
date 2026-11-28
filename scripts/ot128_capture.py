#!/usr/bin/env python3
"""Captura ao vivo do OT128: estatísticas de recepção + PCAP reproduzível (sem root).

Exemplos:
  .venv/bin/python scripts/ot128_capture.py --seconds 10 --pcap data/raw/ot128_$(date +%Y%m%d_%H%M%S).pcap
  .venv/bin/python scripts/ot128_capture.py --seconds 600 --report-every 10 --json results/hardware/rx_600s.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ot128.receiver import receive  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=10.0, help="duração a partir do 1º pacote")
    ap.add_argument("--port", type=int, default=2368)
    ap.add_argument("--pcap", help="grava os pacotes neste arquivo PCAP")
    ap.add_argument("--json", help="salva o resumo em JSON")
    ap.add_argument("--report-every", type=float, default=0.0, help="imprime resumo parcial a cada N s")
    ap.add_argument("--timeout", type=float, default=10.0, help="espera máxima pelo 1º pacote (s)")
    a = ap.parse_args()

    def report(s: dict) -> None:
        print(f"[{s['duration_s']:8.1f}s] {s['pps']:9.1f} pps  {s['mbps_payload']:7.2f} Mbps  "
              f"perdidos={s['loss_by_udp_sequence']} estados={s['lidar_states']}", flush=True)

    st = receive(a.seconds, a.port, a.pcap, first_packet_timeout_s=a.timeout,
                 report_every_s=a.report_every, report=report)
    if st.packets == 0:
        print(f"Nenhum pacote em {a.timeout:.0f} s na porta UDP {a.port}. Verifique link, IP, firewall e modo de rede do WSL.")
        return 2
    s = st.summary()
    ia = np.asarray(st.interarrival_us)
    if ia.size:
        s["interarrival_us"] = {k: round(float(v), 2) for k, v in zip(
            ("p50", "p90", "p99", "p99_9", "max"), np.percentile(ia, [50, 90, 99, 99.9, 100]))}
    if a.pcap:
        s["pcap"] = a.pcap
    print(json.dumps(s, indent=1, ensure_ascii=False))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(s, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
