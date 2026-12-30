#!/usr/bin/env bash
# torch.compile y compilación de modelos: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto y los pesos ===

uv sync --group despliegue
uv run entrenar_cnn.py

# === Un print dentro de forward ===

uv run python compile_error.py

# === Misma salida, primera llamada y tiempo en caliente ===

uv run python compile_bench.py

# === Qué pasa al cambiar el tamaño del lote ===

TORCH_LOGS=recompiles uv run python compile_bench.py 2>&1 | grep -o "\[__recompiles\].*"
