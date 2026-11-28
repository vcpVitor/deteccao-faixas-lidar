"""Segmentação binária de pintura no BEV (marcação × fundo): U-Net compacta com codificador ResNet-18.

Inspirada no SimpleLidarLane (U-Net++/ResNet-18 sobre um canal de intensidade, três classes). Diferenças
deliberadas: saída binária (o único canal radiométrico do OT128 não separa branco de amarelo de forma confiável),
decodificador U-Net simples e um segundo canal de entrada que diz onde há retorno — sem ele, célula vazia e
pavimento escuro ficam quase iguais (0 e ~0,02), e a densidade de pontos do OT128 é outra. Só células com retorno
podem ser pintura: perda e previsão são restritas a elas.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def make_input(bev: np.ndarray) -> np.ndarray:
    """(2, H, W) float32: refletividade (unidade do Pandar128, 0–1) e suporte (1 onde há retorno)."""
    return np.stack([bev, (bev > 0).astype(np.float32)]).astype(np.float32)


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class LaneUNet(nn.Module):
    """Entrada (B, 2, H, W) com H e W múltiplos de 32; saída (B, 1, H, W) em logits."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.conv1 = nn.Conv2d(2, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            w = r.conv1.weight.sum(dim=1, keepdim=True)            # RGB → um canal (refletividade)
            self.conv1.weight.copy_(torch.cat([w, 0.5 * w], dim=1))
        self.bn1, self.relu, self.maxpool = r.bn1, r.relu, r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4 = _Up(512, 256, 256)
        self.up3 = _Up(256, 128, 128)
        self.up2 = _Up(128, 64, 64)
        self.up1 = _Up(64, 64, 32)
        self.up0 = _Up(32, 2, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.relu(self.bn1(self.conv1(x)))                    # 1/2
        s2 = self.layer1(self.maxpool(s1))                         # 1/4
        s3 = self.layer2(s2)                                       # 1/8
        s4 = self.layer3(s3)                                       # 1/16
        d = self.up4(self.layer4(s4), s4)
        d = self.up3(d, s3)
        d = self.up2(d, s2)
        d = self.up1(d, s1)
        return self.head(self.up0(d, x))


def masked_loss(logits: torch.Tensor, target: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """BCE + Dice só nas células com retorno (as demais são fundo por construção)."""
    lg, tg = logits[support], target[support]
    bce = F.binary_cross_entropy_with_logits(lg, tg)
    p = torch.sigmoid(lg)
    dice = 1 - (2 * (p * tg).sum() + 1) / (p.sum() + tg.sum() + 1)
    return bce + dice


def load_predictor(weights: str | Path, device: str = "cuda", threshold: float = 0.5):
    """Função bev → máscara booleana de pintura, e um dicionário com a origem dos pesos."""
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    model = LaneUNet(pretrained=False)
    model.load_state_dict(ck["model"])
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    model.to(dev).eval()

    @torch.inference_mode()
    def predict(bev: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(make_input(bev))[None].to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            prob = torch.sigmoid(model(x).float())[0, 0].cpu().numpy()
        return (prob >= threshold) & (bev > 0)

    return predict, {"weights": str(weights), "threshold": threshold, "device": str(dev),
                     "train_info": ck.get("info", {})}


@torch.inference_mode()
def benchmark(model: nn.Module, shape=(768, 1024), runs: int = 50, device: str = "cuda") -> dict:
    """Latência de inferência (lote 1, fp16) e pico de memória da GPU."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    x = torch.zeros((1, 2, *shape), device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    times = []
    for i in range(runs + 5):
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t = time.perf_counter()
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        if i >= 5:
            times.append((time.perf_counter() - t) * 1e3)
    out = {"shape": list(shape), "runs": runs, "ms_p50": float(np.median(times)),
           "ms_p95": float(np.percentile(times, 95))}
    if dev.type == "cuda":
        out["peak_mem_mb"] = torch.cuda.max_memory_allocated(dev) / 2 ** 20
        out["gpu"] = torch.cuda.get_device_name(dev)
    return out
