#!/usr/bin/env bash
# Transfer learning y modelos preentrenados: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Preparar el taller ===

uv sync
uv run entrenar_cnn.py
