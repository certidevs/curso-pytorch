import csv
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.benchmark import Timer
from torchvision.transforms import v2

from entrenar_cnn import crear_cnn

torch.set_num_threads(1)

datos = Path("datos")
with (datos / "imagenes.csv").open(encoding="utf-8", newline="") as f:
    val = [fila for fila in csv.DictReader(f) if fila["split"] == "val"]
transformar = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
x3 = torch.stack(
    [transformar(Image.open(datos / r["ruta"]).convert("RGB")) for r in val[:3]]
)
x1 = x3[:1]

modelo = crear_cnn()
modelo.load_state_dict(torch.load("modelos/cnn-taller.pt", weights_only=True))
modelo.eval()

def primera_llamada(funcion, x):
    with torch.inference_mode():
        inicio = time.perf_counter()
        salida = funcion(x)
        return salida, (time.perf_counter() - inicio) * 1000

def en_caliente(funcion, x):
    def llamar():
        with torch.inference_mode():
            return funcion(x)
    llamar()
    return Timer("f()", globals={"f": llamar}).blocked_autorange(min_run_time=0.2).median * 1000

referencia, eager_primera = primera_llamada(modelo, x3)

capturado = torch.compile(modelo, backend="aot_eager", fullgraph=True)
salida, _ = primera_llamada(capturado, x3)
torch.testing.assert_close(salida, referencia)
print(f"aot_eager diff max: {(salida - referencia).abs().max().item():.1e}")

cache = tempfile.mkdtemp(prefix="inductor_")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
torch.compiler.reset()
compilado = torch.compile(modelo, fullgraph=True)
salida, inductor_primera = primera_llamada(compilado, x3)
torch.testing.assert_close(salida, referencia, rtol=1e-5, atol=1e-5)
print(f"inductor  diff max: {(salida - referencia).abs().max().item():.1e}")

print()
print("Backend  | Primera llamada | En caliente")
for nombre, funcion, primera in (
    ("eager", modelo, eager_primera),
    ("inductor", compilado, inductor_primera),
):
    print(f"{nombre:8s} | {primera:12.1f} ms | {en_caliente(funcion, x3):8.3f} ms")

print()
print("--- Lote de 1 foto ---")
salida, _ = primera_llamada(compilado, x1)
print("Salida:", tuple(salida.shape))
shutil.rmtree(cache, ignore_errors=True)
