import csv
import os
from pathlib import Path

os.environ["KINETO_LOG_LEVEL"] = "99"

import torch
from PIL import Image
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.benchmark import Timer
from torchvision.transforms import v2

from entrenar_cnn import crear_cnn

torch.set_num_threads(1)

datos = Path("datos")
with (datos / "imagenes.csv").open(encoding="utf-8", newline="") as f:
    primeras = [fila for fila in csv.DictReader(f) if fila["split"] == "val"][:3]

transformar = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

def lectura():
    return torch.stack(
        [transformar(Image.open(datos / r["ruta"]).convert("RGB")) for r in primeras]
    )

modelo = crear_cnn()
modelo.load_state_dict(torch.load("modelos/cnn-taller.pt", weights_only=True))
modelo.eval()
x = lectura()

def forward():
    with torch.inference_mode():
        return modelo(x)

forward()  # calentamiento
with profile(activities=[ProfilerActivity.CPU]) as perfil:
    with record_function("lectura"):
        lectura()
    with record_function("forward"):
        forward()
con_perfilador = {e.key: e.cpu_time_total for e in perfil.key_averages()}

con_timer = {}
for nombre, funcion in (("lectura", lectura), ("forward", forward)):
    medida = Timer("f()", globals={"f": funcion}).blocked_autorange(min_run_time=0.2)
    con_timer[nombre] = medida.median * 1e6

print("Tramo    | Con perfilador | Con Timer")
for nombre, microsegundos in con_timer.items():
    print(f"{nombre:8s} | {con_perfilador[nombre]:11.0f} us | {microsegundos:6.0f} us")
parte = 100 * con_timer["lectura"] / sum(con_timer.values())
print(f"La lectura es el {parte:.0f} % del total medido con Timer")
