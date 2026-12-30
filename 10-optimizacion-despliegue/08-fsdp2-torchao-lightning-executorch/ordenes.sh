#!/usr/bin/env bash
# FSDP2: repartir los parámetros: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto ===

uv sync --group despliegue

# === Trocea la red y da un paso ===

uv run torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29512 fsdp2_taller.py 2>/dev/null
