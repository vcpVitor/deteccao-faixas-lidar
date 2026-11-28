"""Decomposição das falhas do corredor no teste do estudo 1 e sucesso conjunto por estação.

Para cada uma das seis execuções finais (três configurações, sem e com a extensão de 8 m), separa os quadros com os
dois limites anotados numa estação em três grupos: acerto (os dois limites a até 0,20 m), sem centro (o método não
fornece um dos limites na estação) e centro com erro (fornece os dois, mas ao menos um passa da tolerância).
Lê só os summary.json de results/lanes/estudo1_final; não recalcula métricas.

Uso (da raiz do workspace): python3 -I scripts/tcc_falhas_corredor.py
Saída: results/lanes/estudo1_final/falhas_corredor.json
"""
import json
from pathlib import Path

R = Path("results/lanes/estudo1_final")
EXECUCOES = ["classico_absoluto", "classico_razao", "rede",
             "classico_absoluto_ext8m", "classico_razao_ext8m", "rede_ext8m"]


def main():
    saida = {"descricao": __doc__.strip().splitlines()[0], "fonte": str(R / "<execucao>/summary.json"),
             "execucoes": {}}
    for nome in EXECUCOES:
        s = json.load(open(R / nome / "summary.json", encoding="utf-8"))
        por_estacao = {}
        for estacao, d in s["total"]["corridor"].items():
            c = d["center"]
            n = c["gt_frames"]
            acerto = round(c["sucesso_conjunto"] * n)
            com_centro = round(c["disponibilidade"] * n)
            por_estacao[estacao] = {"quadros_anotados": n, "acerto": acerto, "sem_centro": n - com_centro,
                                    "centro_com_erro": com_centro - acerto,
                                    "sucesso_conjunto": c["sucesso_conjunto"]}
        saida["execucoes"][nome] = por_estacao
    destino = R / "falhas_corredor.json"
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False, indent=1)
    for nome, est in saida["execucoes"].items():
        e = est["10m"]
        print(f"{nome:<26} 10 m: {e['acerto']} acerto, {e['sem_centro']} sem centro, {e['centro_com_erro']} com erro "
              f"(de {e['quadros_anotados']}) | sucesso por estação: "
              + ", ".join(f"{k} {v['sucesso_conjunto']:.2f}" for k, v in est.items()))


if __name__ == "__main__":
    main()
