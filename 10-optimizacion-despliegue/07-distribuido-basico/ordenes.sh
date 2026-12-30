#!/usr/bin/env bash
# Entrenamiento distribuido con DDP: las órdenes de la lección, en orden.
# Cópialas de una en una en una terminal abierta en esta carpeta.

# === Prepara el proyecto ===

uv sync --group despliegue

# === Reparte ocho fotos entre dos rangos ===

uv run torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29511 ddp_taller.py 2>/dev/null

# === Sin DistributedSampler ===

uv run torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29513 ddp_sin_sampler.py 2>/dev/null
