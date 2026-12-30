import csv
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.transforms import v2

from entrenar_cnn import crear_cnn

torch.set_num_threads(1)

datos = Path("datos")
with (datos / "imagenes.csv").open(encoding="utf-8", newline="") as f:
    primeras = [fila for fila in csv.DictReader(f) if fila["split"] == "val"][:3]
transformar = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
x = torch.stack(
    [transformar(Image.open(datos / r["ruta"]).convert("RGB")) for r in primeras]
)
y = torch.tensor([0 if r["clase"] == "correcta" else 1 for r in primeras])

modelo = crear_cnn()
modelo.load_state_dict(torch.load("modelos/cnn-taller.pt", weights_only=True))
optimizador = torch.optim.SGD(modelo.parameters(), lr=0.01)
scaler = torch.amp.GradScaler("cpu")

def calcular():
    optimizador.zero_grad()
    with torch.autocast("cpu", dtype=torch.float16):
        perdida = nn.functional.cross_entropy(modelo(x), y)
    scaler.scale(perdida).backward()

calcular()
scaler.unscale_(optimizador)
norma = torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
scaler.step(optimizador)
scaler.update()
print(f"Paso correcto | norma {norma.item():.3f} | escala {scaler.get_scale():.0f}")

calcular()
scaler.unscale_(optimizador)
try:
    scaler.unscale_(optimizador)
except RuntimeError as err:
    print("Error:", err)
