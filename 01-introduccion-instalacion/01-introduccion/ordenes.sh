#!/usr/bin/env bash
# Introducción a PyTorch: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto ===

uv sync

# === Entrenar la recta ===

uv run python ajustar_diametro.py --ajuste 0.5

# === Si el ajuste no es un número ===

uv run python ajustar_diametro.py --ajuste medio
uv run python ajustar_diametro.py --ajuste 0.5

# === Tu turno ===

uv run python ajustar_diametro.py --ajuste 0.75
