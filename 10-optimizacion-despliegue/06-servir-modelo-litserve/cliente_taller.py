import base64
import csv
import io
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import torch
from PIL import Image
from torchvision.transforms import v2

from entrenar_cnn import crear_cnn
from servidor_taller import CLASES

URL = "http://127.0.0.1:8009"
datos = Path("datos")
with (datos / "imagenes.csv").open(encoding="utf-8", newline="") as f:
    val = [r for r in csv.DictReader(f) if r["split"] == "val"][:3]

transformar = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
modelo = crear_cnn()
modelo.load_state_dict(torch.load("modelos/cnn-taller.pt", weights_only=True))
modelo.eval()
x = torch.stack(
    [transformar(Image.open(datos / r["ruta"]).convert("RGB")) for r in val]
)
with torch.inference_mode():
    directas = torch.softmax(modelo(x), dim=1)

def enviar(bytes_foto):
    texto = base64.b64encode(bytes_foto).decode("ascii")
    return httpx.post(f"{URL}/predict", json={"imagen": texto}, timeout=10)

def esperar_servidor():
    for _ in range(120):
        try:
            if httpx.get(f"{URL}/health", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise RuntimeError("El servidor no arranca: mira servidor.log")

with open("servidor.log", "w") as registro:
    proceso = subprocess.Popen(
        [sys.executable, "servidor_taller.py"],
        stdout=registro, stderr=subprocess.STDOUT, start_new_session=True,
    )
    try:
        esperar_servidor()
        fotos = [(datos / r["ruta"]).read_bytes() for r in val]
        with ThreadPoolExecutor(max_workers=2) as hilos:
            respuestas = list(hilos.map(enviar, fotos[:2]))
        respuestas.append(enviar(fotos[2]))

        for fila, probs, respuesta in zip(val, directas, respuestas):
            cuerpo = respuesta.json()
            indice = int(probs.argmax())
            assert respuesta.status_code == 200 and cuerpo["clase"] == CLASES[indice]
            assert abs(cuerpo["probabilidad"] - float(probs[indice])) < 1e-5
            print(
                f"{Path(fila['ruta']).stem} real={fila['clase']:8s} "
                f"HTTP {respuesta.status_code} {cuerpo} | directa={probs[indice]:.5f}"
            )

        print("\n")
        pequena = io.BytesIO()
        Image.new("RGB", (16, 16)).save(pequena, format="PNG")
        for nombre, bytes_foto in (("Texto", b"no soy un PNG"), ("16 x 16", pequena.getvalue())):
            respuesta = enviar(bytes_foto)
            print(f"{nombre:8s} HTTP {respuesta.status_code} {respuesta.json()}")
    finally:
        os.killpg(proceso.pid, signal.SIGTERM)
        proceso.wait(timeout=10)
