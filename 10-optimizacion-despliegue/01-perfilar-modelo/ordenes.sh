#!/usr/bin/env bash
# Perfilar un modelo con PyTorch Profiler: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto y los pesos ===

uv sync --group despliegue
uv run entrenar_cnn.py

# === Perfila el forward ===

uv run python perfilar_cnn.py

# === Separa la lectura de las fotos ===

uv run python perfilar_lectura.py
