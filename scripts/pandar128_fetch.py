#!/usr/bin/env python3
"""Baixa um subconjunto do Pandar128 por HTTP Range, sem baixar os ZIPs de 30–45 GB.

  index : lê o diretório central de cada ZIP (~1–2 MB cada) e lista trajetos e quadros
  fetch : baixa, de cada trajeto, um quadro a cada --every (entrada BEV + rótulo), o JSON de resolução e as
          polilinhas anotadas (~3 MB por trajeto)

Os arquivos ficam em data/public/pandar128/ (fora do git) com o mesmo layout de dentro do ZIP. Cada arquivo tem o
CRC-32 conferido; os já presentes com o mesmo tamanho são pulados.

Uso:
  .venv/bin/python scripts/pandar128_fetch.py index
  .venv/bin/python scripts/pandar128_fetch.py fetch --archives test.zip --every 20
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.lanes.pandar128 import (  # noqa: E402
    ARCHIVES, HF_BASE, HttpRangeReader, fetch_entry, group_frames, load_index, read_central_directory,
    safe_relpath, save_index,
)

ROOT = WS / "data/public/pandar128"


def get_index(archive: str, refresh: bool = False):
    path = ROOT / "index" / f"{archive}.json"
    if path.exists() and not refresh:
        return load_index(path)
    reader = HttpRangeReader(HF_BASE + archive)
    entries = read_central_directory(reader)
    save_index(path, archive, reader.size, entries)
    print(f"  {archive}: {len(entries)} entradas, diretório central lido com {reader.bytes_read / 1e6:.2f} MB")
    return reader.size, entries


def cmd_index(a) -> None:
    for archive in a.archives:
        _, entries = get_index(archive, a.refresh)
        frames = group_frames(entries)
        print(f"{archive}: {len(frames)} trajetos")
        for (split, trace), t in sorted(frames.items()):
            n_in, n_tg = len(t["inputs"]), len(t["targets"])
            mb = sum(e.compressed_size for e in t["inputs"].values()) / 1e6
            print(f"  {split}/{trace}: {n_in} entradas BEV, {n_tg} rótulos, {mb:.0f} MB comprimidos de BEV")


def cmd_fetch(a) -> None:
    jobs = []
    for archive in a.archives:
        _, entries = get_index(archive)
        for (split, trace), t in sorted(group_frames(entries).items()):
            if a.traces and trace not in a.traces:
                continue
            ks = sorted(set(t["inputs"]) & set(t["targets"]))[a.offset::a.every][:a.max_per_trace]
            sel = [t["inputs"][k] for k in ks] + [t["targets"][k] for k in ks]
            sel += [t[key] for key in ("resolution", "polylines") if t[key] is not None]
            for e in sel:
                dst = ROOT / safe_relpath(e.name)
                if not (dst.exists() and dst.stat().st_size == e.size):
                    jobs.append((archive, e, dst))
    total = sum(e.compressed_size for _, e, _ in jobs)
    print(f"{len(jobs)} arquivos a baixar, {total / 1e6:.1f} MB comprimidos")
    if not jobs or a.dry_run:
        return
    readers = {archive: HttpRangeReader(HF_BASE + archive) for archive in {j[0] for j in jobs}}

    def work(job):
        archive, e, dst = job
        data = fetch_entry(readers[archive], e)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return len(data)

    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(work, j) for j in jobs]), 1):
            done += fut.result()
            if i % 50 == 0 or i == len(jobs):
                net = sum(r.bytes_read for r in readers.values())
                print(f"  {i}/{len(jobs)} arquivos | {net / 1e6:.1f} MB de rede | {time.time() - t0:.0f} s", flush=True)
    print(f"Concluído: {sum(r.bytes_read for r in readers.values()) / 1e6:.1f} MB lidos da rede, "
          f"{done / 1e6:.1f} MB gravados em {ROOT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("--archives", nargs="+", default=list(ARCHIVES), choices=ARCHIVES)
    p.add_argument("--refresh", action="store_true")
    p.set_defaults(fn=cmd_index)
    p = sub.add_parser("fetch")
    p.add_argument("--archives", nargs="+", default=list(ARCHIVES), choices=ARCHIVES)
    p.add_argument("--traces", nargs="*", default=None, help="só estes trajetos (nome completo)")
    p.add_argument("--every", type=int, default=20, help="um quadro a cada N (quadros vizinhos são quase iguais)")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--max-per-trace", type=int, default=10_000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_fetch)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
