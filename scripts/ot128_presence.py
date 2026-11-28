#!/usr/bin/env python3
"""Monitora a PRESENÇA do fluxo do OT128 e registra cada parada/retomada (diagnóstico de intermitência).

Para cada transição imprime uma linha e grava em CSV: horário, evento, duração do estado anterior,
pacotes/s e — na retomada — uptime e nº de inicializações lidos via PTC (0x09). Se o uptime não
zerou, a pausa NÃO foi reinicialização do sensor (aponta para enlace/cabo/caixa).

Uso: .venv/bin/python scripts/ot128_presence.py --csv results/hardware/presence.csv [--gap 1.0]
Pode rodar junto com outras capturas (broadcast + SO_REUSEADDR entregam a todos os sockets).
Ao terminar (fim de --hours, Ctrl+C ou SIGTERM) grava FIM_MONITOR com a duração do estado em curso,
para que o CSV documente também o intervalo final sem transições.
"""
from __future__ import annotations

import argparse
import csv
import signal
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ot128.ptc import PtcClient, parse_status  # noqa: E402
from ot128.receiver import open_socket  # noqa: E402


def ptc_snapshot(host: str) -> tuple[str, str, str]:
    try:
        s = parse_status(PtcClient(host, timeout=2.0).query(0x09).payload)
        return str(s["system_uptime_s"]), str(s["startup_times"]), str(s["motor_speed_rpm"])
    except Exception as e:  # noqa: BLE001 - diagnóstico: registra qualquer falha
        return "", "", f"ptc_erro:{type(e).__name__}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=2368)
    ap.add_argument("--lidar", default="192.168.1.201")
    ap.add_argument("--gap", type=float, default=1.0, help="segundos sem pacotes para declarar parada")
    ap.add_argument("--csv", default="results/hardware/presence.csv")
    ap.add_argument("--hours", type=float, default=24.0)
    a = ap.parse_args()

    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(a.csv).exists()
    f = open(a.csv, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["time", "event", "previous_state_s", "pps_while_up", "uptime_s", "startup_times", "rpm_or_error"])
    sock = open_socket(a.port, rcvbuf=8 << 20)
    sock.settimeout(a.gap)
    buf = bytearray(2048)
    state = {"up": None, "t_state": time.monotonic(), "n_up": 0}
    end = time.monotonic() + a.hours * 3600

    def log(event: str, dur: float, pps: float, snap=("", "", "")) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        w.writerow([datetime.now().isoformat(timespec="seconds"), event, f"{dur:.1f}", f"{pps:.0f}", *snap])
        f.flush()
        extra = f" | PTC uptime={snap[0]} s, boots={snap[1]}, {snap[2]}" if any(snap) else ""
        print(f"{ts} {event} (estado anterior durou {dur:.1f} s{', %.0f pps' % pps if pps else ''}){extra}", flush=True)

    stop = {"requested": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(requested=True))
    try:
        _watch(sock, buf, a, end, stop, log, state)
    except KeyboardInterrupt:
        pass
    now = time.monotonic()
    dur = now - state["t_state"]
    log("FIM_MONITOR", dur, state["n_up"] / max(dur, 1e-9) if state["up"] else 0)
    f.close()
    return 0


def _watch(sock, buf, a, end, stop, log, state) -> None:
    """Laço principal; ``state`` guarda up/t_state/n_up para o registro final."""
    while time.monotonic() < end and not stop["requested"]:
        up, t_state, n_up = state["up"], state["t_state"], state["n_up"]
        try:
            _, (src_ip, _) = sock.recvfrom_into(buf)
            if src_ip != a.lidar:          # ignora testes locais (ex.: replay em 127.0.0.1)
                continue
            if up is not True:
                now = time.monotonic()
                log("FLUXO_ATIVO" if up is None else "FLUXO_VOLTOU", now - t_state, 0, ptc_snapshot(a.lidar))
                up, t_state, n_up = True, now, 0
            n_up += 1
        except socket.timeout:
            if up is not False:
                now = time.monotonic()
                dur = now - t_state - a.gap
                log("SEM_FLUXO" if up is None else "FLUXO_PAROU", dur, n_up / max(dur, 1e-9) if up else 0)
                up, t_state = False, now - a.gap
        state.update(up=up, t_state=t_state, n_up=n_up)


if __name__ == "__main__":
    raise SystemExit(main())
