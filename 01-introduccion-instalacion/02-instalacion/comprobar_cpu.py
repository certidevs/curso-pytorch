import csv
from pathlib import Path

import torch

with Path("datos/calibracion.csv").open(encoding="utf-8", newline="") as fichero:
    filas = list(csv.DictReader(fichero))[:2]

valores = [float(fila["ajuste_mm"]) for fila in filas]
ajustes = torch.tensor(valores).reshape(-1, 1)

print("Ajustes (mm):", [round(valor, 6) for valor in valores])
print("Forma:", tuple(ajustes.shape))
print("Tipo:", ajustes.dtype)
print("Dispositivo:", ajustes.device)
print("CUDA disponible:", torch.cuda.is_available())
print("MPS disponible:", torch.backends.mps.is_available())
print("Versión ROCm/HIP:", torch.version.hip)
