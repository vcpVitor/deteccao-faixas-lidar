#!/usr/bin/env python3
"""Tempo de uma sessão de windows/capture_session.py: relógio do OT128 × host, e atraso da ZED.

OT128: cada pacote traz a hora UTC do sensor (µs) e o PCAP traz a chegada no host (µs, relógio preciso
do Windows). Ajusta offset e deriva pela envoltória inferior (``ot128.sync.fit_clock_model``) e mede o
atraso de chegada acima dessa envoltória: fila da NIC, moderação de interrupção e leitura do processo.
ZED: de ``frames.csv``, ``host_after_ns − zed_image_ns`` (da imagem até o grab devolver) e
``zed_current_ns − zed_image_ns`` (idade da imagem quando o SDK a entrega).

Não declara sincronização entre os sensores: o atraso fixo de cada um até o host não é observável só
com estes dados (ver ``ClockModel.validated_with``: exige um evento visto pelos dois).

Uso:
  .venv/bin/python scripts/session_timing.py /mnt/c/ot128/sessions/<sessão> [--json saída.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ot128 import protocol as P  # noqa: E402
from ot128.decoder import _utc_to_ns, stack_payloads  # noqa: E402
from ot128.pcap import iter_udp  # noqa: E402
from ot128.sync import fit_clock_model  # noqa: E402

PCTS = (50, 90, 99, 99.9, 100)


def _pcts(values: np.ndarray, scale: float, nd: int = 3) -> dict:
    if not len(values):
        return {}
    return {("max" if q == 100 else f"p{q:g}"): round(float(v) / scale, nd) for q, v in zip(PCTS, np.percentile(values, PCTS))}


def lidar_times(pcap: Path, port: int = 2368, chunk: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    """(sensor_ns, host_ns) de cada pacote OT128 do PCAP."""
    sensor, host, payloads, stamps = [], [], [], []

    def flush() -> None:
        raw, lay, keep = stack_payloads(payloads)
        if not len(keep):
            return
        t = lay.tail
        dt = raw[:, t + P.TAIL_DATETIME: t + P.TAIL_DATETIME + 6]
        o = t + P.TAIL_UTC_FRACTION_US
        frac = (raw[:, o].astype(np.uint32) | (raw[:, o + 1].astype(np.uint32) << 8)
                | (raw[:, o + 2].astype(np.uint32) << 16) | (raw[:, o + 3].astype(np.uint32) << 24))
        sensor.append(_utc_to_ns(dt, frac))
        host.append(np.asarray(stamps, dtype=np.int64)[keep])

    for r in iter_udp(pcap, dst_port=port):
        payloads.append(r.payload)
        stamps.append(r.ts_ns)
        if len(payloads) >= chunk:
            flush()
            payloads, stamps = [], []
    if payloads:
        flush()
    return (np.concatenate(sensor) if sensor else np.empty(0, np.int64),
            np.concatenate(host) if host else np.empty(0, np.int64))


def lidar_report(sensor_ns: np.ndarray, host_ns: np.ndarray) -> dict:
    model = fit_clock_model(sensor_ns, host_ns, reference="host Windows (GetSystemTimePreciseAsFileTime; PCAP em µs)")
    elapsed = (sensor_ns - model.epoch_ns).astype(np.float64)
    predicted = sensor_ns + model.offset_ns + np.rint(elapsed * model.drift_ppm * 1e-6).astype(np.int64)
    above = (host_ns - predicted).astype(np.float64)              # ≥ 0 salvo ruído da envoltória
    # Medida que não depende do ajuste: atraso acima do mínimo da própria janela de 1 s. Se o leitor
    # fica atrás o tempo todo, o mínimo da janela também atrasa e isto SUBESTIMA o atraso real.
    delay = host_ns - sensor_ns
    win = (sensor_ns - sensor_ns[0]) // 1_000_000_000
    starts = np.flatnonzero(np.r_[True, np.diff(win) != 0])
    wmin = np.minimum.reduceat(delay, starts)
    above_win = (delay - np.repeat(wmin, np.diff(np.r_[starts, len(delay)]))).astype(np.float64)
    host_span = float(host_ns[-1] - host_ns[0]) / 1e9
    return {
        "packets": int(len(sensor_ns)),
        "span_s": round(float(sensor_ns[-1] - sensor_ns[0]) / 1e9, 3),
        "sensor_minus_host_s": round(-model.offset_ns / 1e9, 6),
        "clock_model": {"offset_ns": model.offset_ns, "drift_ppm": round(model.drift_ppm, 3),
                        "envelope_residual_p99_us": round(model.residual_p99_ns / 1e3, 1), "fit_windows": model.fit_windows,
                        "validated": model.validated},
        "host_span_minus_sensor_span_ms": round((host_span - float(sensor_ns[-1] - sensor_ns[0]) / 1e9) * 1e3, 3),
        "fit_reliable": bool(model.residual_p99_ns < 2_000_000),
        "arrival_above_envelope_ms": _pcts(above, 1e6),
        "arrival_above_window_min_ms": _pcts(above_win, 1e6),
        "arrival_above_envelope_fraction": {"gt_1ms": round(float(np.mean(above > 1e6)), 5),
                                            "gt_10ms": round(float(np.mean(above > 10e6)), 5)},
        "sensor_time_non_increasing": int(np.sum(np.diff(sensor_ns) <= 0)),
    }


def zed_report(frames_csv: Path) -> dict:
    img, cur, after = [], [], []
    with frames_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["zed_image_ns"]:
                img.append(int(row["zed_image_ns"]))
                cur.append(int(row["zed_current_ns"]))
                after.append(int(row["host_after_ns"]))
    img, cur, after = (np.asarray(v, dtype=np.int64) for v in (img, cur, after))
    return {
        "frames": int(len(img)),
        "grab_return_minus_image_ms": _pcts((after - img).astype(np.float64), 1e6),
        "current_minus_image_ms": _pcts((cur - img).astype(np.float64), 1e6),
        "image_interval_ms": _pcts(np.diff(img).astype(np.float64), 1e6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="pasta da sessão (ou um .pcap avulso)")
    ap.add_argument("--json", type=Path, help="padrão: <sessão>/timing.json")
    a = ap.parse_args()

    if a.session.suffix == ".pcap":                      # só o OT128
        sensor_ns, host_ns = lidar_times(a.session)
        out = {"pcap": a.session.name, "ot128": lidar_report(sensor_ns, host_ns)}
        print(json.dumps(out, indent=1, ensure_ascii=False))
        if a.json:
            a.json.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        return 0
    out = {"session": a.session.name}
    sensor_ns, host_ns = lidar_times(a.session / "ot128" / "ot128.pcap")
    out["ot128"] = lidar_report(sensor_ns, host_ns)
    frames = sorted(a.session.glob("zed/*/frames.csv"))
    out["zed"] = zed_report(frames[0]) if frames else None
    out["note"] = ("offset do OT128 inclui o menor atraso de rede (não observável); atrasos fixos dos sensores até o "
                   "host não medidos: sincronismo entre ZED e OT128 ainda não validado")
    dest = a.json or (a.session / "timing.json")
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
