"""Variação entre treinos da rede: cinco sementes (unet_r18_s1..s5) contra o modelo principal (unet_r18_v1).

Mesma configuração de treino, mesmos dados e mesma avaliação do estudo 1; o modelo principal e os números do teste
continuam os do estudo 1 (estudo1_final). Este resumo mede só quanto os resultados mudam de um treino para outro.

Uso (da raiz do workspace): python3 -I results/lanes/sementes_20261109/resumo_sementes.py
"""
import json
import statistics as st
from pathlib import Path

R = Path("results/lanes/sementes_20261109")
CHUVA, URBANO = "Veh01_20231019_114352_021", "Veh01_20231110_131951_005"


def ler(caminho):
    return json.load(open(caminho, encoding="utf-8"))


def metricas(teste, ext, val):
    t, e = teste["total"], ext["total"]
    c, ce = t["corridor"]["10m"]["center"], e["corridor"]["10m"]["center"]
    return {
        "iam_f1": t["iam_f1"], "iam_precisao": t["iam_precision"], "iam_revocacao": t["iam_recall"],
        "celula_f1": t["cell_f1"],
        "sucesso_10m": c["sucesso_conjunto"], "disponibilidade_10m": c["disponibilidade"],
        "erro_centro_p50_cm": 100 * c["err_p50_m"],
        "sucesso_10m_ext8": ce["sucesso_conjunto"], "disponibilidade_10m_ext8": ce["disponibilidade"],
        "iam_f1_chuva": teste["per_trace"][CHUVA]["iam_f1"], "iam_f1_urbano": teste["per_trace"][URBANO]["iam_f1"],
        "iam_f1_validacao": val["total"]["iam_f1"],
    }


def main():
    principal = metricas(ler("results/lanes/estudo1_final/rede/summary.json"),
                         ler("results/lanes/estudo1_final/rede_ext8m/summary.json"),
                         ler("results/lanes/sensibilidade_classico_20261027/rede_validacao/summary.json"))
    absoluto = ler("results/lanes/estudo1_final/classico_absoluto/summary.json")["total"]
    razao = ler("results/lanes/estudo1_final/classico_razao/summary.json")["total"]
    sementes = {}
    for s in range(1, 6):
        sementes[f"s{s}"] = metricas(ler(R / f"s{s}_teste/summary.json"), ler(R / f"s{s}_teste_ext8m/summary.json"),
                                     ler(R / f"s{s}_validacao/summary.json"))
        sementes[f"s{s}"]["melhor_f1_val_treino"] = ler(R / f"treino/train_unet_r18_s{s}.json")["best_val_f1"]

    resumo = {}
    for k in principal:
        v = [m[k] for m in sementes.values()]
        resumo[k] = {"media": st.mean(v), "desvio": st.stdev(v), "min": min(v), "max": max(v),
                     "principal": principal[k]}
    menor_vantagem = min(m["iam_f1"] for m in sementes.values()) - max(absoluto["iam_f1"], razao["iam_f1"])
    saida = {"descricao": __doc__.strip().splitlines()[0], "principal": principal, "sementes": sementes,
             "resumo": resumo, "tradicional": {"absoluto_iam_f1": absoluto["iam_f1"], "razao_iam_f1": razao["iam_f1"]},
             "menor_vantagem_iam_f1_sobre_o_tradicional": menor_vantagem}
    with open(R / "resumo.json", "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False, indent=1)

    print(f"{'métrica':<26}{'principal':>10}{'média':>9}{'desvio':>9}{'mín':>8}{'máx':>8}")
    for k, r in resumo.items():
        print(f"{k:<26}{r['principal']:>10.3f}{r['media']:>9.3f}{r['desvio']:>9.3f}{r['min']:>8.3f}{r['max']:>8.3f}")
    print(f"tradicional: absoluto {absoluto['iam_f1']:.3f}, razão {razao['iam_f1']:.3f}; "
          f"menor vantagem de uma semente sobre o melhor tradicional: {menor_vantagem:+.3f}")


if __name__ == "__main__":
    main()
