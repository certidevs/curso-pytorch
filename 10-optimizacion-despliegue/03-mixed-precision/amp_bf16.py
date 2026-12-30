import csv
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.benchmark import Timer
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
modelo.eval()

def predecir_fp32():
    with torch.inference_mode():
        return modelo(x)

def predecir_bf16():
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        return modelo(x)

fp32, bf16 = predecir_fp32(), predecir_bf16()
print("Peso de la primera capa:", modelo[0].weight.dtype)
print("Logits FP32:", fp32.dtype, "| bytes por elemento:", fp32.element_size())
print("Logits BF16:", bf16.dtype, "| bytes por elemento:", bf16.element_size())
print("\n")
diferencia = (bf16.float() - fp32).abs().max().item()
print(f"Diferencia máxima BF16 frente a FP32: {diferencia:.5f}")
print("argmax FP32:", fp32.argmax(1).tolist(), "| BF16:", bf16.argmax(1).tolist())

for nombre, funcion in (("FP32", predecir_fp32), ("BF16", predecir_bf16)):
    medida = Timer("f()", globals={"f": funcion}).blocked_autorange(min_run_time=0.2)
    print(f"Latencia {nombre}: {medida.median * 1000:.2f} ms")

modelo.train()
optimizador = torch.optim.SGD(modelo.parameters(), lr=0.01)
with torch.autocast("cpu", dtype=torch.bfloat16):
    perdida = nn.functional.cross_entropy(modelo(x), y)
perdida.backward()
optimizador.step()
print(f"Paso BF16: pérdida {perdida.item():.4f} | peso {modelo[0].weight.dtype}")
