#!/usr/bin/env bash
# Entrenamiento con precisión mixta: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto y los pesos ===

uv sync --group despliegue
uv run entrenar_cnn.py

# === Compara FP32 y BF16 ===

uv run python amp_bf16.py

# === GradScaler con float16 ===

uv run python amp_fp16_scaler.py
