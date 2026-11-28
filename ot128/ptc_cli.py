"""CLI PTC somente leitura.

  python -m ot128.ptc_cli info                 # inventário: SN, PN, firmware, MAC
  python -m ot128.ptc_cli status               # uptime, RPM, temperaturas, nº de boots, PTP
  python -m ot128.ptc_cli calib [--out DIR]    # baixa a correção angular da unidade (CSV com SHA-256 verificado)
  python -m ot128.ptc_cli raw 0xA9             # resposta crua de outro comando da lista somente-leitura
Opções: --host 192.168.1.201 --port 9347
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .calibration import AngleCorrection
from .ptc import READ_ONLY_COMMANDS, PtcClient, parse_inventory, parse_status


def save_verified_angle_correction(text: str, path: str | Path) -> AngleCorrection:
    """Valida integralmente a resposta PTC antes de criar ou substituir ``path``."""
    correction = AngleCorrection.from_csv_text(text, source="PTC 0x05", require_sha=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(text)
    return correction


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["info", "status", "calib", "raw"])
    ap.add_argument("code", nargs="?", help="para 'raw': código do comando (ex.: 0xA9)")
    ap.add_argument("--host", default="192.168.1.201")
    ap.add_argument("--port", type=int, default=9347)
    ap.add_argument("--out", default="config/calibration")
    a = ap.parse_args()
    c = PtcClient(a.host, a.port)
    if a.cmd == "info":
        print(json.dumps(parse_inventory(c.query(0x07).payload), indent=1, ensure_ascii=False))
    elif a.cmd == "status":
        print(json.dumps(parse_status(c.query(0x09).payload), indent=1, ensure_ascii=False))
    elif a.cmd == "calib":
        sn = parse_inventory(c.query(0x07).payload)["serial_number"]
        text = c.query(0x05).payload.decode("ascii", "replace")
        out = Path(a.out) / f"OT128_{sn}_angle_correction.csv"
        try:
            correction = save_verified_angle_correction(text, out)
        except ValueError as exc:
            print(f"erro: correção angular recebida não foi salva: {exc}", file=sys.stderr)
            return 3
        print(f"{out}: {len(correction.elevation_deg)} canais, SHA-256 OK")
    else:
        code = int(a.code, 0)
        if code not in READ_ONLY_COMMANDS:
            raise SystemExit(f"0x{code:02X} não é somente leitura (permitidos: {[hex(k) for k in READ_ONLY_COMMANDS]})")
        r = c.query(code)
        print(json.dumps({"cmd": hex(r.cmd), "return_code": r.return_code, "len": len(r.payload), "hex": r.payload.hex()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
