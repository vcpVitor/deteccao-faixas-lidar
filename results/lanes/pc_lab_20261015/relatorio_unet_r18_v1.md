# Treino Pandar128 — unet_r18_v1

GPU: NVIDIA GeForce RTX 4080 SUPER, 16 GB nominais (16.376 MiB no nvidia-smi; 15.56 GiB visíveis ao torch). Driver 580.173.02; CUDA máximo do driver 13.0; runtime do torch 12.6; cuDNN 90501.
Python 3.12.3; torch 2.7.1+cu126; torchvision 0.22.1+cu126; NumPy 2.2.6. `torch.cuda.is_available() == True`.
Espaço livre inicial em /home: 182.2 GiB (mais de 20 GB). Temporários e caches foram direcionados para /home porque a partição de /tmp estava cheia.

Treino: 3974 quadros, 17 trajetos; validação usada por época: 180 quadros, 6 trajetos. Teste: 363 quadros com retorno, 6 trajetos. Treino, validação e teste sem trajetos em comum. Amostragem de download: treino a cada 5; validação/teste a cada 20. O treino aplica ainda --val-every 2 e exclui k=0, conforme o código original.

Dados locais: 18.66 GB (17.38 GiB), acima da estimativa de ~13 GB. As entradas publicadas são float32 e os rótulos uint8, na grade 768 × 1024; os comandos e a seleção de quadros foram mantidos. O download transferiu cerca de 542 MB de trechos dos ZIPs, além dos índices.

| Época | F1 validação | Tempo treino + validação (min) |
|---:|---:|---:|
| 1 | 0.758963 | 1.471 |
| 2 | 0.778561 | 1.457 |
| 3 | 0.792086 | 1.459 |
| 4 | 0.748716 | 1.458 |
| 5 | 0.788882 | 1.459 |
| 6 | 0.795530 | 1.457 |
| 7 | 0.796843 | 1.458 |
| 8 | 0.797128 | 1.457 |
| 9 | 0.792595 | 1.459 |
| 10 | 0.793810 | 1.457 |
| 11 | 0.794146 | 1.457 |
| 12 | 0.795555 | 1.457 |

Melhor época: 8, F1 0.797128. O checkpoint empacotado é dessa época.
Tempo total das épocas: 17.51 min. Pico de memória alocada pelo torch no treino: 3077.5 MiB. Esse valor não representa a VRAM total ocupada por todos os processos.
Inferência dos pesos entregues, lote 1, FP16, 768 × 1024, 5 aquecimentos e 50 medições: p50 7.36 ms; p95 8.11 ms; pico alocado 486.2 MiB.
O benchmark original no JSON de treino usa o modelo da última época: p50 7.13 ms; p95 7.90 ms. O benchmark adicional acima usa o checkpoint selecionado.

| Detector | IAM-F1 | F1 por célula | IAM-F1 chuva |
|---|---:|---:|---:|
| Rede | 0.790321 | 0.814402 | 0.725129 |
| Rede + extensão 8 m | 0.790321 | 0.814402 | 0.725129 |
| Clássico | 0.623230 | 0.440592 | 0.370679 |

IAM usa tolerância lateral de 0,2 m e reamostragem de 0,1 m, conforme o pacote; não é uma reprodução numérica direta da tabela do artigo. A extensão de 8 m afeta o corredor, preservando segmentação e IAM.

| Distância | Detector | Disp. esq. | Disp. dir. | Disp. centro | Erro centro p50/p95 (m) |
|---:|---|---:|---:|---:|---:|
| 5m | Rede | 31.7% | 30.0% | 25.7% | 0.0259 / 0.0986 |
| 5m | Rede + extensão 8 m | 69.8% | 74.0% | 69.2% | 0.0296 / 0.1050 |
| 5m | Clássico | 30.5% | 30.3% | 26.0% | 0.0248 / 0.0992 |
| 10m | Rede | 55.9% | 54.8% | 51.7% | 0.0244 / 0.0963 |
| 10m | Rede + extensão 8 m | 91.5% | 94.1% | 91.3% | 0.0329 / 0.1304 |
| 10m | Clássico | 48.9% | 50.1% | 44.6% | 0.0254 / 0.0978 |
| 15m | Rede | 73.9% | 76.2% | 70.7% | 0.0249 / 0.0998 |
| 15m | Rede + extensão 8 m | 93.3% | 95.0% | 92.6% | 0.0272 / 0.1116 |
| 15m | Clássico | 67.5% | 69.0% | 63.0% | 0.0231 / 0.1024 |
| 20m | Rede | 82.8% | 83.8% | 78.5% | 0.0234 / 0.0981 |
| 20m | Rede + extensão 8 m | 91.6% | 94.3% | 92.4% | 0.0257 / 0.1162 |
| 20m | Clássico | 77.3% | 80.6% | 74.2% | 0.0232 / 0.1008 |
| 30m | Rede | 36.3% | 36.0% | 27.3% | 0.0214 / 0.0813 |
| 30m | Rede + extensão 8 m | 78.8% | 78.1% | 72.0% | 0.0277 / 0.0993 |
| 30m | Clássico | 36.0% | 39.2% | 28.7% | 0.0274 / 0.0916 |

Disponibilidade dos limites exige erro ≤ 0,5 m entre previsão e anotação. Disponibilidade do centro exige os dois limites previstos e anotados; seu erro é calculado nos quadros disponíveis, sem corte de erro. As definições são as dos scripts originais.

| Detector | Máscara p50/p95 (ms) | Geometria p50/p95 (ms) | Soma p50/p95 (ms) |
|---|---:|---:|---:|
| Rede | 9.8 / 10.6 | 10.8 / 15.1 | 20.7 / 25.1 |
| Rede + extensão 8 m | 9.8 / 10.5 | 10.6 / 15.0 | 20.4 / 25.0 |
| Clássico | 17.2 / 18.8 | 21.3 / 34.0 | 38.9 / 51.4 |

Tempos no teste calculados do frames.csv, que arredonda cada etapa a 0,1 ms. A soma inclui máscara e ajuste geométrico; não inclui leitura de disco, métricas, desenho nem toda a seleção do corredor.

Alterações de código: nenhuma nos arquivos originais do ZIP, verificado por SHA-256. Compatibilidade: NumPy fixado em 2.2.6, porque 2.5.2 não expõe np.lib.format._read_array_header. Adicionados somente runtime_env.sh e auxiliares de execução/relatório em logs/. Nenhuma mudança em rede, perda, aumentos, geometrias, métricas ou separação dos dados.
Ambiente isolado em .venv; versões exatas em logs/requirements-lock.txt. Os dois kernels Jupyter preexistentes precisaram liberar a GPU antes do treino.

SHA-256 dos pesos: `2685cf04bab0caefe54c75561a4e9c1f3bf3ce81b5fdd78d267fd7f3c16c3445`.
