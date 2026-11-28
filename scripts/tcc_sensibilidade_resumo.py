#!/usr/bin/env python3
"""Resumo das buscas de parâmetros do método tradicional (só treino e validação; o teste não é usado).

Junta a busca ampliada de 27/10 (sensibilidade_classico_20261027), a segunda ampliação (..._20261114) e a checagem
das bordas (..._20261114b). Para cada variante: o melhor candidato de treino entre todas as combinações avaliadas, os
vizinhos dele em cada eixo e a faixa de IAM-F1 de treino no platô, além da validação do melhor.
Uso: .venv/bin/python scripts/tcc_sensibilidade_resumo.py
Saída: results/lanes/sensibilidade_classico_20261114b/resumo.json
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import sys

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.provenance import provenance  # noqa: E402

PASTAS = ("results/lanes/sensibilidade_classico_20261027", "results/lanes/sensibilidade_classico_20261114",
          "results/lanes/sensibilidade_classico_20261114b")
SAIDA = WS / "results/lanes/sensibilidade_classico_20261114b/resumo.json"
EIXOS = {"absoluta": ("t_min", "k_mad", "c_min"), "razao": ("k_mad", "ratio_min")}


def variante(cfg):
    return "razao" if cfg["ratio_min"] > 0 and cfg["c_min"] == 0 else "absoluta"


def main():
    linhas, manifestos = {}, set()
    for pasta in PASTAS:
        s = json.loads((WS / pasta / "resultados.json").read_text())
        if s.get("test_usado"):
            raise ValueError(f"{pasta}: o teste foi usado")
        manifestos.add(s["entradas_sha256"])
        for r in s["results"]:
            chave = (r["split"], json.dumps(r["config"], sort_keys=True))
            if chave in linhas and abs(linhas[chave]["iam_f1"] - r["iam_f1"]) > 1e-12:
                raise ValueError(f"mesma configuração com resultados diferentes: {chave}")
            linhas[chave] = {**r, "pasta": pasta}
    if len(manifestos) != 1:
        raise ValueError("as buscas não usaram as mesmas entradas")
    treino = [r for (sp, _), r in linhas.items() if sp == "train"]
    validacao = {json.dumps(r["config"], sort_keys=True): r for (sp, _), r in linhas.items() if sp == "validation"}
    resumo = {}
    for nome, eixos in EIXOS.items():
        rs = [r for r in treino if variante(r["config"]) == nome]
        if nome == "absoluta":
            rs = [r for r in rs if r["config"]["ratio_min"] == 0]       # o diagnóstico com razão 1,4 fica de fora
        melhor = max(rs, key=lambda r: (r["iam_f1"], r["sucesso_10m"]))
        cfg = melhor["config"]
        vizinhos = {}
        for eixo in eixos:
            mesmos = [r for r in rs if all(r["config"][e] == cfg[e] for e in eixos if e != eixo)]
            valores = sorted({r["config"][eixo] for r in mesmos})
            i = valores.index(cfg[eixo])
            vizinhos[eixo] = {
                "valor": cfg[eixo], "testados_com_os_demais_fixos": valores,
                "abaixo": None if i == 0 else {"valor": valores[i - 1], "iam_f1": next(
                    r["iam_f1"] for r in mesmos if r["config"][eixo] == valores[i - 1])},
                "acima": None if i == len(valores) - 1 else {"valor": valores[i + 1], "iam_f1": next(
                    r["iam_f1"] for r in mesmos if r["config"][eixo] == valores[i + 1])}}
        v = validacao.get(json.dumps(cfg, sort_keys=True))
        if v is None:
            raise ValueError(f"{nome}: melhor candidato sem validação")
        resumo[nome] = {"combinacoes_treino": len(rs), "melhor_treino": melhor, "validacao": v, "vizinhos": vizinhos}
    # platô da absoluta: contraste fixo no do melhor, todos os pisos e multiplicadores testados
    c = resumo["absoluta"]["melhor_treino"]["config"]["c_min"]
    plato = [r["iam_f1"] for r in treino if variante(r["config"]) == "absoluta" and r["config"]["ratio_min"] == 0
             and r["config"]["c_min"] == c and 0.3 <= r["config"]["t_min"] <= 0.45 and r["config"]["k_mad"] <= 1.0]
    resumo["absoluta"]["plato_c_fixo"] = {"c_min": c, "pisos": [0.3, 0.45], "multiplicadores": [0.0, 1.0],
                                          "combinacoes": len(plato), "iam_f1_min": min(plato),
                                          "iam_f1_max": max(plato), "amplitude": max(plato) - min(plato)}
    # contraste da absoluta com piso 0,40 e multiplicador 0,5 (grade completa de 14/11)
    contraste = {r["config"]["c_min"]: r["iam_f1"] for r in treino if variante(r["config"]) == "absoluta"
                 and r["config"]["ratio_min"] == 0 and r["config"]["t_min"] == 0.4 and r["config"]["k_mad"] == 0.5
                 and r["config"]["c_min"] in (0.15, 0.2, 0.25)}
    resumo["absoluta"]["contraste_piso040_mult05"] = {f"c{round(k * 100):03d}": v for k, v in sorted(contraste.items())}
    # multiplicador da razão com razão 1,7 (buscas de 27/10 e 14/11)
    mult = sorted((r["config"]["k_mad"], r["iam_f1"]) for r in treino if variante(r["config"]) == "razao"
                  and r["config"]["ratio_min"] == 1.7 and r["config"]["k_mad"] <= 1.0)
    resumo["razao"]["plato_razao_17"] = {"multiplicadores": [k for k, _ in mult], "iam_f1": [v for _, v in mult],
                                         "iam_f1_min": min(v for _, v in mult), "iam_f1_max": max(v for _, v in mult),
                                         "amplitude": max(v for _, v in mult) - min(v for _, v in mult)}
    info = {"data": date.today().isoformat(), "pastas": list(PASTAS), "entradas_sha256": manifestos.pop(),
            "teste_usado": False, "selecao": "maior IAM-F1 no treino entre todas as combinações; desempate pelo "
            "sucesso conjunto a 10 m; validação só do melhor", **resumo,
            "procedencia": provenance(WS, ("scripts/tcc_sensibilidade_resumo.py",))}
    SAIDA.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(SAIDA)
    for nome in EIXOS:
        r = resumo[nome]
        print(nome, r["combinacoes_treino"], r["melhor_treino"]["config"], round(r["melhor_treino"]["iam_f1"], 4),
              "val", round(r["validacao"]["iam_f1"], 4))
        for e, v in r["vizinhos"].items():
            print("  ", e, v["valor"], "abaixo", v["abaixo"], "acima", v["acima"])
    print(resumo["absoluta"]["plato_c_fixo"])
    print(resumo["absoluta"]["contraste_piso040_mult05"])
    print(resumo["razao"]["plato_razao_17"])


if __name__ == "__main__":
    main()
