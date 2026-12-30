#!/usr/bin/env bash
# Servir un modelo con LitServe: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto y los pesos ===

uv sync --group despliegue
uv run entrenar_cnn.py

# === Arranca, pregunta y compara ===

uv run python cliente_taller.py

head -5 servidor.log

# === El lote en el registro ===

grep -E "lote|POST" servidor.log
