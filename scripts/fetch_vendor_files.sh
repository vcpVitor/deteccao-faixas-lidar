#!/usr/bin/env bash
# Baixa os arquivos do fabricante e os repositórios de referência em versões fixas (para third_party/, fora do git).
# Confere os SHA-256 dos arquivos analisados em 13/10/2026; se a Hesai publicar versões novas, o script avisa.
set -uo pipefail
WS="$(cd "$(dirname "$0")/.." && pwd)"
TP="$WS/third_party"
mkdir -p "$TP/hesai-docs" "$TP/hesai-correction"
U=https://www.hesaitech.com/wp-content/uploads

fetch() {  # destino url sha256
  if [ ! -s "$1" ]; then curl -fsSL -o "$1" "$2" || { echo "FALHA ao baixar $2 (o site pode ter mudado; ver https://www.hesaitech.com/downloads/)"; return; }; fi
  got=$(sha256sum "$1" | cut -d' ' -f1)
  [ "$got" = "$3" ] && echo "ok   $(basename "$1")" || echo "AVISO $(basename "$1"): sha256 diferente do analisado ($got)"
}
fetch "$TP/hesai-docs/OT128_User_Manual_O01-en-260810.pdf" "$U/2026/08/OT128_User_Manual_O01-en-260810.pdf" 4558d6cce9a624f8ee4b269d15a365a8fef47e1fa2828a1ff219f609a88536b7
fetch "$TP/hesai-docs/Pandar128E3X_v4p5_User_Manual_128-en-251110.pdf" "$U/2025/11/Pandar128E3X_v4p5_User_Manual_128-en-251110.pdf" dbbc1fc023cb1ef84bf3e462b979de3f101c65693a159bd474bcf94485d263de
fetch "$TP/hesai-correction/OT128_Angle-Correction-File-1.csv" "$U/2024/12/OT128_Angle-Correction-File-1.csv" 1982b9e7ac0b566a9e3d024764048b86979cb1a51295ba651561adf8406850ef
fetch "$TP/hesai-correction/OT128-Firetime-Correction-File_20240108.zip" "$U/2024/12/OT128-Firetime-Correction-File_20240108.zip" ee2ea5ae20ff098fe48854d873f744c7e9bca23bc23226bff58082af9d9b19f1

clone() {  # repo tag dir [--recurse]
  [ -d "$TP/$3" ] && { echo "ok   $3 (já existe)"; return; }
  git -c advice.detachedHead=false clone -q --depth 1 --branch "$2" ${4:-} "https://github.com/$1.git" "$TP/$3" && echo "ok   $3 @ $2"
}
clone HesaiTechnology/HesaiLidar_SDK_2.0 v2.0.12 HesaiLidar_SDK_2.0
clone HesaiTechnology/HesaiLidar_ROS_2.0 v2.0.12 HesaiLidar_ROS_2.0 "--recurse-submodules --shallow-submodules"
clone tier4/nebula v1.3.0 nebula
