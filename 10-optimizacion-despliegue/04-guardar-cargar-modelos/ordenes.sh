#!/usr/bin/env bash
# Guardar y cargar pesos y checkpoints: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto y los pesos ===

uv sync --group despliegue
uv run entrenar_cnn.py

# === Guarda los pesos y un checkpoint ===

uv run python guardar_modelo.py

# === Carga en otro proceso y reanuda ===

uv run python guardar_modelo.py
uv run python cargar_modelo.py
