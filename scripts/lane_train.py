#!/usr/bin/env python3
"""Treina a segmentação binária de pintura (ot128.lanes.net.LaneUNet) nos quadros baixados do Pandar128.

Treino nos trajetos de treino; escolha do melhor epoch pelo F1 por célula na validação (trajetos separados).
O teste fica para scripts/lane_eval_pandar128.py --detector net, com a mesma geometria do clássico.

Aumentos pensados para a transferência ao OT128: espelhamento lateral, escala de refletividade (calibração
radiométrica diferente) e descarte aleatório de retornos (densidade diferente).

Saída: pesos em data/models/lanes/<nome>.pt (fora do git) e histórico em results/lanes/train_<nome>.json.

Uso:
  .venv/bin/python scripts/lane_train.py --name unet_r18_v1 --epochs 12 --batch 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.lanes.net import LaneUNet, benchmark, make_input, masked_loss  # noqa: E402
from ot128.lanes.pandar128 import iter_local_frames, load_frame  # noqa: E402
from ot128.provenance import provenance  # noqa: E402

ROOT = WS / "data/public/pandar128"
CODE = ("ot128/lanes/*.py", "scripts/lane_train.py")


class BevDataset(Dataset):
    def __init__(self, frames, augment: bool, seed: int = 0):
        self.frames, self.augment = frames, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i):
        bev, lab = load_frame(self.frames[i])
        lab = (lab > 0).astype(np.float32)
        if self.augment:
            rng = np.random.default_rng(self.rng.integers(1 << 31) + i)
            if rng.random() < 0.5:                                   # espelho lateral (y → −y)
                bev, lab = bev[::-1].copy(), lab[::-1].copy()
            sup = bev > 0
            bev = np.where(sup, np.clip(bev * rng.uniform(0.7, 1.3), 1 / 255, 1.0), 0).astype(np.float32)
            drop = rng.uniform(0.0, 0.4)
            if drop > 0:
                keep = rng.random(bev.shape) >= drop
                bev = np.where(keep, bev, 0).astype(np.float32)
                lab = np.where(keep, lab, 0).astype(np.float32)
        return torch.from_numpy(make_input(bev)), torch.from_numpy(lab)[None]


def evaluate(model, loader, dev) -> dict:
    model.eval()
    tp = fp = fn = 0
    losses = []
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            sup = x[:, 1:2] > 0
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lg = model(x)
            losses.append(float(masked_loss(lg.float(), y, sup)))
            p = (torch.sigmoid(lg.float()) >= 0.5) & sup
            t = y > 0.5
            tp += int((p & t).sum())
            fp += int((p & ~t).sum())
            fn += int((~p & t).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"loss": float(np.mean(losses)), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-9)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="unet_r18")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=2, help="usa 1 a cada N quadros de validação baixados")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="usa só N quadros de treino sorteados (teste rápido)")
    ap.add_argument("--seed", type=int, default=0,
                    help="fixa inicialização, ordem dos lotes e aumentos (o cuDNN ainda pode variar levemente)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = [f for f in iter_local_frames(ROOT, splits=("train",))]
    val = [f for i, f in enumerate(iter_local_frames(ROOT, splits=("validation",))) if i % a.val_every == 0]
    train = [f for f in train if f.k > 0]
    val = [f for f in val if f.k > 0]
    if a.limit:
        pick = np.random.default_rng(0).choice(len(train), min(a.limit, len(train)), replace=False)
        train = [train[i] for i in sorted(pick)]
        val = val[::max(1, len(val) // max(1, a.limit // 4))]
    print(f"treino: {len(train)} quadros de {len({f.trace for f in train})} trajetos | "
          f"validação: {len(val)} quadros de {len({f.trace for f in val})} trajetos | {dev}")
    tl = DataLoader(BevDataset(train, augment=True, seed=a.seed), batch_size=a.batch, shuffle=True,
                    num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0,
                    generator=torch.Generator().manual_seed(a.seed))
    vl = DataLoader(BevDataset(val, augment=False), batch_size=2, shuffle=False, num_workers=a.workers,
                    pin_memory=True)
    model = LaneUNet(pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    models_dir = WS / "data/models/lanes"
    models_dir.mkdir(parents=True, exist_ok=True)
    hist, best = [], -1.0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    prov = provenance(WS, CODE)
    info = {"date": str(date.today()), "name": a.name, "args": vars(a),
            "commit": prov["commit"], "procedencia": prov,
            "train_traces": sorted({f.trace for f in train}), "val_traces": sorted({f.trace for f in val}),
            "train_frames": len(train), "val_frames": len(val)}
    for ep in range(a.epochs):
        model.train()
        t0, losses = time.time(), []
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            sup = x[:, 1:2] > 0
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lg = model(x)
            loss = masked_loss(lg.float(), y, sup)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        v = evaluate(model, vl, dev)
        rec = {"epoch": ep + 1, "train_loss": float(np.mean(losses)), "val": v, "minutes": (time.time() - t0) / 60}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if v["f1"] > best:
            best = v["f1"]
            torch.save({"model": model.state_dict(), "info": {**info, "epoch": ep + 1, "val": v}},
                       models_dir / f"{a.name}.pt")
    info["train_peak_mem_mb"] = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == "cuda" else None
    info["history"] = hist
    info["best_val_f1"] = best
    info["inference_benchmark"] = benchmark(model, device=dev.type) if dev.type == "cuda" else None
    out = WS / "results/lanes" / f"train_{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(info, open(out, "w"), indent=1)
    print(f"melhor F1 de validação {best:.3f} | pesos: {models_dir / (a.name + '.pt')} | histórico: {out}")
    print("inferência:", info["inference_benchmark"])


if __name__ == "__main__":
    main()
