#!/usr/bin/env bash
# ExecuTorch: inferencia desde un .pte: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto y los pesos ===

uv sync --group despliegue

uv run entrenar_cnn.py

# === Del modelo al fichero ===

uv run python executorch_taller.py 2>/dev/null
