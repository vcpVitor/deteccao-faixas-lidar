# Variação entre treinos da rede: cinco sementes (09/11/2026)

O modelo principal do estudo 1 (`unet_r18_v1`) foi treinado uma vez, sem semente fixa. Aqui o mesmo treino foi
repetido com as sementes 1 a 5 (`unet_r18_s1` a `unet_r18_s5`) e avaliado como no estudo 1, para medir quanto o
resultado muda de um treino para outro. O modelo principal e os números do teste continuam os de `estudo1_final`.

## Procedência

- Treino no PC do laboratório (RTX 4080 SUPER) em 05/11, com o pacote `sementes_pc_lab.zip`: `scripts/lane_train.py
  --name unet_r18_sN --seed N --epochs 12 --batch 4 --workers 4`. Código de treino com SHA-256 `2ac9fa53…c7f` nos cinco
  históricos, igual ao do workspace; mesmos 17 trajetos de treino (3974 quadros) e 6 de validação (180) do modelo
  principal; 12 épocas em todos; cada peso salvo é a melhor época do histórico.
- Trazido em `unet_r18_seeds_1a5_resultados.zip` (SHA-256 `f370e21c…bf6`, conferido; zip íntegro). A sessão remota
  caiu durante a transferência, sem efeito nos arquivos.
- Avaliação neste notebook (RTX 3050) com `scripts/lane_eval_pandar128.py`, commit `d069974`, árvore limpa.
- Pesos fora do git, em `data/models/lanes/`:

| Peso | SHA-256 |
|---|---|
| `unet_r18_s1.pt` | `f2718e7db896789855a754b697b24cb8d29bd5d7066789be58b6944ccebe0d8a` |
| `unet_r18_s2.pt` | `53005618b5f12909a2b33e1c605645bf762a57f7a315ece54538928521c3505a` |
| `unet_r18_s3.pt` | `e64e96f9134998c534aad18886f2eaa5f63af8cf1b0ab51d9ec41f879e0d455f` |
| `unet_r18_s4.pt` | `56858f1cebc99954595e6b331650b1912f88a5e1bfc9728dd159ab7ff7118a7d` |
| `unet_r18_s5.pt` | `e608627f7513c23616fcc6b5b853a9a508bce28c1bd1b305140d1226209a1773` |

## Resultado (`resumo.json`)

| Teste (363 quadros) | Principal | Sementes: média ± desvio | Faixa |
|---|---|---|---|
| IAM-F1 | 0,790 | 0,787 ± 0,004 | 0,781–0,791 |
| F1 por célula | 0,814 | 0,816 ± 0,005 | 0,810–0,822 |
| Sucesso conjunto a 10 m | 0,508 | 0,507 ± 0,011 | 0,495–0,523 |
| Sucesso a 10 m com extensão de 8 m | 0,882 | 0,896 ± 0,023 | 0,870–0,920 |
| IAM-F1 no trajeto com chuva | 0,725 | 0,730 ± 0,016 | 0,709–0,749 |
| IAM-F1 no trajeto urbano | 0,684 | 0,687 ± 0,008 | 0,676–0,694 |
| IAM-F1 na validação (365 quadros) | 0,743 | 0,745 ± 0,007 | 0,735–0,751 |

- O modelo principal é um treino típico: fica dentro da faixa das sementes em todas as medidas, menos o erro mediano
  do centro (2,4 cm contra 2,6–2,9 cm), diferença de poucos milímetros.
- A menor vantagem de uma semente sobre o melhor método tradicional no IAM-F1 é de +0,120 (principal: +0,128). O desvio
  entre treinos (0,004) é muito menor que os intervalos de confiança das diferenças no estudo 1 (por trajeto,
  0,061 a 0,255): a variação de treino não muda a conclusão.
- A vantagem na chuva se repete nas cinco sementes (0,709 a 0,749, contra 0,00 da variante absoluta).

## Como refazer

```bash
R=results/lanes/sementes_20261109
for s in 1 2 3 4 5; do
  .venv/bin/python scripts/lane_eval_pandar128.py --splits test --detector net --weights data/models/lanes/unet_r18_s$s.pt --overlays 0 --out $R/s${s}_teste
  .venv/bin/python scripts/lane_eval_pandar128.py --splits test --detector net --weights data/models/lanes/unet_r18_s$s.pt --overlays 0 --extend 8 --out $R/s${s}_teste_ext8m
  .venv/bin/python scripts/lane_eval_pandar128.py --splits validation --detector net --weights data/models/lanes/unet_r18_s$s.pt --overlays 0 --out $R/s${s}_validacao
done
python3 -I $R/resumo_sementes.py
```
