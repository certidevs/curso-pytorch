import csv
import json
import os
from pathlib import Path

os.environ["KINETO_LOG_LEVEL"] = "99"  # el perfilador no escribe sus avisos internos

import torch
from PIL import Image
from torch.profiler import ProfilerActivity, profile, record_function
from torch.utils.benchmark import Timer
from torchvision.transforms import v2

from entrenar_cnn import crear_cnn

torch.set_num_threads(1)

datos = Path("datos")
with (datos / "imagenes.csv").open(encoding="utf-8", newline="") as f:
    val = [fila for fila in csv.DictReader(f) if fila["split"] == "val"]

primeras = val[:3]
transformar = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
x = torch.stack([transformar(Image.open(datos / r["ruta"]).convert("RGB")) for r in primeras])

modelo = crear_cnn()
modelo.load_state_dict(torch.load("modelos/cnn-taller.pt", weights_only=True))
modelo.eval()

print("Fotos:", [Path(r["ruta"]).name for r in primeras])

with torch.inference_mode():
    modelo(x)  # calentamiento
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as perfil:
        with record_function("forward_cnn"):
            logits = modelo(x)

print("Entrada:", tuple(x.shape), "| logits:", tuple(logits.shape))
print()
print(perfil.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))
print()

perfil.export_chrome_trace("traza.json")
traza = json.loads(Path("traza.json").read_text(encoding="utf-8"))
bloque = next(e for e in traza["traceEvents"] if e.get("name") == "forward_cnn")

def solo_forward():
    with torch.inference_mode():
        return modelo(x)

medida = Timer("f()", globals={"f": solo_forward}).blocked_autorange(min_run_time=0.2)
print(f"forward_cnn en la traza:        {bloque['dur']:5.0f} us")
print(f"forward sin perfilador (Timer): {medida.median * 1e6:5.0f} us")
print(f"Por foto, sin perfilador:       {medida.median * 1e6 / len(x):5.0f} us")
