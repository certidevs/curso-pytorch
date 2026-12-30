#!/usr/bin/env bash
# Exportar a ONNX con lote dinámico: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto y los pesos ===

uv sync --group despliegue
uv run entrenar_cnn.py

# === Exporta y comprueba la paridad ===

uv run python exportar_onnx.py

# === Lote fijo y otro tamaño ===

uv run python onnx_fijo_error.py
