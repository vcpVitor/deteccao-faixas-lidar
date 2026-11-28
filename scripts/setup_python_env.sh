#!/usr/bin/env bash
# Cria o ambiente Python do workspace em .venv (sem sudo). Usa uv se existir; senão venv + pip.
set -euo pipefail
WS="$(cd "$(dirname "$0")/.." && pwd)"
cd "$WS"
PY=${PYTHON:-python3.10}
command -v "$PY" >/dev/null || PY=python3
if command -v uv >/dev/null; then
  uv venv .venv --python "$(command -v "$PY")"
  uv pip install --python .venv/bin/python -r requirements.txt
else
  "$PY" -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
.venv/bin/python -c "import numpy, scipy, open3d, sklearn; print('ok: numpy', numpy.__version__, '| open3d', open3d.__version__)"
