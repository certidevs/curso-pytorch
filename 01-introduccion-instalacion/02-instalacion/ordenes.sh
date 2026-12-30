#!/usr/bin/env bash
# Instalación de PyTorch: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Antes de empezar ===

curl -LsSf https://astral.sh/uv/install.sh | sh

# === El proyecto del taller ===

uv sync
uv run python comprobar.py

# === En qué dispositivo está un tensor ===

uv run python comprobar_cpu.py

# === Un proyecto tuyo, con pip ===

mkdir entorno-propio
cd entorno-propio
uv venv --seed --python 3.12 .venv

source .venv/bin/activate

python -m pip install torch==2.16.0 torchvision==0.29.2 ipykernel

python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install ipykernel

# === Cuando import torch falla ===

deactivate
uv venv --python 3.12 .venv-vacia
source .venv-vacia/bin/activate
python -c "import torch"

python -c "import os, sys; print(os.path.relpath(sys.executable))"

deactivate
source .venv/bin/activate
python -c "import os, sys; print(os.path.relpath(sys.executable))"
python -m pip list | grep torch

deactivate
cd ..
