#!/usr/bin/env bash
# Cuantización de pesos con TorchAO: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto y los pesos ===

uv sync --group despliegue

uv run entrenar_cnn.py

# === Cuantiza una copia y compara ===

uv run python cuantizar_torchao.py 2>/dev/null

# === El fallo de creer que tienes una copia ===

uv run python cuantizar_sin_copia.py 2>/dev/null
