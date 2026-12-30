"""Comprueba que el entorno funciona: PyTorch, los datos y un ajuste pequeño.

    uv run comprobar.py
"""
import csv
import sys
from pathlib import Path

import torch
import torchvision
from torch import nn

DATOS = Path(__file__).resolve().parent / "datos"
FILAS = {"calibracion": 24, "sensores": 720, "imagenes": 480, "partes": 240}

print("Python:     ", sys.version.split()[0])
print("PyTorch:    ", torch.__version__)
print("TorchVision:", torchvision.__version__)

tablas = {}
for nombre, esperadas in FILAS.items():
    with (DATOS / f"{nombre}.csv").open(encoding="utf-8", newline="") as f:
        tablas[nombre] = list(csv.DictReader(f))
    if len(tablas[nombre]) != esperadas:
        sys.exit(f"datos/{nombre}.csv trae {len(tablas[nombre])} filas y deberían ser {esperadas}. Descomprime el ZIP otra vez.")
if faltan := [x["ruta"] for x in tablas["imagenes"] if not (DATOS / x["ruta"]).is_file()]:
    sys.exit(f"Faltan {len(faltan)} fotos en datos/imagenes. Descomprime el ZIP otra vez.")
print("Datos:       ", ", ".join(f"{n} ({len(t)})" for n, t in tablas.items()))

torch.manual_seed(1701)
x = torch.tensor([[float(f["ajuste_mm"])] for f in tablas["calibracion"]])
y = torch.tensor([[float(f["variacion_diametro_mm"])] for f in tablas["calibracion"]])
modelo = nn.Linear(1, 1)
optimizador = torch.optim.SGD(modelo.parameters(), lr=0.15)
for _ in range(60):
    optimizador.zero_grad()
    nn.functional.mse_loss(modelo(x), y).backward()
    optimizador.step()
with torch.inference_mode():
    cambio = modelo(torch.tensor([[0.5]])).item()
texto = f"{cambio:.4f}".replace(".", ",")
if abs(cambio - 2) > 0.05:
    sys.exit(f"La recta de prueba da {texto} mm y debería dar alrededor de 2. Borra .venv y repite uv sync.")
print(f"Prueba:       con un ajuste de 0,5 mm, el diámetro cambia {texto} mm")
print("Todo listo.")
