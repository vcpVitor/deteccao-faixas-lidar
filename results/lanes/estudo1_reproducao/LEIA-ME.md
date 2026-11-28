# Reprodução do estudo 1 em commit limpo (20/10/2026)

As seis execuções de `../estudo1_final/` refeitas com as configurações gravadas nos próprios `summary.json`, em
commit limpo (`e02aa90`; procedência em cada `summary.json`, campo `procedencia`). Resultado: as 195 métricas de
cada execução são idênticas às de `estudo1_final` (a única "diferença" é NaN × NaN: o clássico absoluto não prevê
nada no trajeto de chuva). O `frames.csv` daqui traz também, por quadro, os erros dos limites e do centro em cada
estação, usados por `scripts/lane_bootstrap.py` para os intervalos de confiança em `incerteza.json`
(commit `0b078c0`). `estudo1_final` continua sendo a fonte dos números do texto (`plano/numeros.md` do TCC).
