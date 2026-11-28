# Detecção de faixas com LiDAR

Código e resultados do trabalho de conclusão de curso *Detecção de faixas com LiDAR: comparação entre abordagens
tradicionais e baseadas em redes neurais convolucionais* (Engenharia de Software, Universidade de Brasília, 2026).

O trabalho compara, na detecção das linhas que delimitam as faixas, um método tradicional por limiar adaptativo de
refletividade (variantes absoluta e por razão) e uma rede neural convolucional (U-Net com codificador ResNet-18).
Os dois métodos trabalham sobre a mesma vista superior da nuvem de pontos e passam pela mesma etapa que traça as
linhas e calcula o deslocamento lateral do veículo. A avaliação usa o *dataset* público Pandar128; o código para o
LiDAR Hesai OT128, usado no estudo em vias de Brasília, também está aqui.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `ot128/` | leitura dos pacotes do OT128 e sincronização; em `ot128/lanes/`, a vista superior, o método tradicional, a rede, a etapa comum, as métricas (F1 por célula, IAM-F1, linhas da faixa do carro), o *bootstrap* e o deslocamento lateral |
| `scripts/` | treino, avaliação, busca de parâmetros, comparação de deslocamentos e geração das figuras e números do texto (`tcc_*.py`) |
| `tests/` | testes automáticos (`pytest`) |
| `config/` | arquivos de configuração do OT128 |
| `results/lanes/` | resultados registrados do estudo com o *dataset* público (métricas, intervalos de confiança, curvas e registros do treino, repetições com cinco sementes, buscas de parâmetros) |
| `results/figuras_tcc/` | figuras de dados do texto, cada uma com um JSON de origem |

## Ambiente

Python 3.10 ou mais novo. As dependências gerais estão em `requirements.txt`; a rede usa também PyTorch e
torchvision (o treino registrado usou `torch==2.7.1+cu126`, ver `results/lanes/pc_lab_20261015/logs/requirements-lock.txt`).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install torch torchvision
.venv/bin/python -m pytest -q
```

Alguns testes do OT128 precisam dos arquivos do fabricante, baixados por `scripts/fetch_vendor_files.sh`; sem eles,
esses testes são pulados.

## Dados

O *dataset* Pandar128 não é redistribuído aqui. O script `scripts/pandar128_fetch.py` baixa, dos arquivos publicados
pelos autores do *dataset*, um quadro a cada 5 nos trajetos de treino e um a cada 20 nos de validação e de teste, para
`data/public/pandar128/`. A lista de trajetos de cada parte está no Apêndice A do texto.

## Reprodução do estudo com o *dataset* público

```bash
python scripts/lane_train.py --name unet_r18_v1 --epochs 12 --batch 4
python scripts/lane_eval_pandar128.py --splits test --detector net \
    --weights data/models/lanes/unet_r18_v1.pt
python scripts/lane_eval_pandar128.py --splits test --detector classic \
    --classic '{"t_min":0.45,"k_mad":2,"c_min":0.2,"ratio_min":0}'
python scripts/lane_eval_pandar128.py --splits test --detector classic \
    --classic '{"t_min":0.05,"k_mad":1.5,"c_min":0,"ratio_min":1.4}'
python scripts/lane_bootstrap.py --dir results/lanes/estudo1_reproducao
python scripts/lane_frames_summary.py --dir results/lanes/estudo1_final
python scripts/tcc_resumo.py
python scripts/tcc_figuras.py
python scripts/lane_tune_stream.py --workers 4
python scripts/lane_train.py --name unet_r18_s1 --seed 1 --epochs 12 --batch 4
python scripts/lane_eval_pandar128.py --splits test --detector net \
    --weights data/models/lanes/unet_r18_s1.pt --overlays 0
```

As duas avaliações do método tradicional correspondem às variantes absoluta e por razão. Os dois últimos comandos
se repetem para as sementes 2 a 5. O prolongamento de 8 m das linhas é ligado com `--extend 8`.

O treino original não fixou a semente aleatória e, por isso, não sai idêntico; as cinco repetições com semente fixa
medem a variação entre treinos. Os pesos da rede não estão no repositório.

## Procedência

Cada resultado em `results/` registra a versão do código que o gerou. Esses identificadores se referem ao histórico
de desenvolvimento, que fica num repositório privado do laboratório; este repositório público parte do estado do
código usado no texto.

## Licença

MIT. Ver `LICENSE`.
