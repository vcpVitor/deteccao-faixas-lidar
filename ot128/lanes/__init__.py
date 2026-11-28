"""Detecção de faixas por LiDAR: BEV métrico, referência clássica, geometria do corredor e métricas.

Módulos:
  bev       — grade BEV (convenção do Pandar128), referencial da via e rasterização
  classic   — candidatos de pintura por refletividade (limiar adaptativo por distância)
  geometry  — agrupamento, ajuste de curvas e seleção do corredor
  metrics   — F1 por célula, IAM-F1 (polilinhas) e erro lateral do corredor
  pandar128 — leitura parcial (HTTP Range) e carregamento seguro do dataset Pandar128
"""
