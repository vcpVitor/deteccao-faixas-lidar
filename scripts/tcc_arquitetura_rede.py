#!/usr/bin/env python3
"""Arquitetura da rede para o TCC: dimensões de cada nível da U-Net, número de parâmetros e tempo total do treino.

Lê a própria classe LaneUNet (sem pesos) e o histórico do treino principal no PC do laboratório. Alimenta a figura
da arquitetura (texto/figuras/unet.tex) e a Tabela de configuração do treino.
Uso: .venv/bin/python scripts/tcc_arquitetura_rede.py
Saída: results/figuras_tcc/arquitetura_rede.json
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys

import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.lanes.net import LaneUNet  # noqa: E402
from ot128.provenance import provenance  # noqa: E402

HISTORICO = WS / "results/lanes/pc_lab_20261015/train_unet_r18_v1.json"
SAIDA = WS / "results/figuras_tcc/arquitetura_rede.json"


def main():
    m = LaneUNet(pretrained=False).eval()
    codificador = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")
    n = {"total": 0, "codificador": 0, "decodificador": 0}
    for nome, p in m.named_parameters():
        n["total"] += p.numel()
        n["codificador" if nome.split(".")[0] in codificador else "decodificador"] += p.numel()

    x = torch.zeros(1, 2, 768, 1024)
    niveis = {}
    with torch.no_grad():
        s1 = m.relu(m.bn1(m.conv1(x)))
        s2 = m.layer1(m.maxpool(s1))
        s3 = m.layer2(s2)
        s4 = m.layer3(s3)
        b = m.layer4(s4)
        d4 = m.up4(b, s4)
        d3 = m.up3(d4, s3)
        d2 = m.up2(d3, s2)
        d1 = m.up1(d2, s1)
        d0 = m.up0(d1, x)
        y = m.head(d0)
    for nome, t in (("entrada", x), ("s1", s1), ("s2", s2), ("s3", s3), ("s4", s4), ("fundo", b),
                    ("d4", d4), ("d3", d3), ("d2", d2), ("d1", d1), ("d0", d0), ("saida", y)):
        niveis[nome] = {"canais": int(t.shape[1]), "altura": int(t.shape[2]), "largura": int(t.shape[3])}

    h = json.loads(HISTORICO.read_text())
    minutos = [e["minutes"] for e in h["history"]]
    info = {"data": date.today().isoformat(), "parametros": n, "niveis": niveis,
            "treino": {"origem": str(HISTORICO.relative_to(WS)), "epocas": len(minutos),
                       "minutos_por_epoca": minutos, "minutos_total": sum(minutos)},
            "procedencia": provenance(WS, ("scripts/tcc_arquitetura_rede.py", "ot128/lanes/net.py"))}
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(SAIDA)
    print(json.dumps({"parametros": n, "minutos_total": info["treino"]["minutos_total"]}))


if __name__ == "__main__":
    main()
