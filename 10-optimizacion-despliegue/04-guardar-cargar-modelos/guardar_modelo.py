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
    filas = list(csv.DictReader(f))
transformar = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

def cargar(split):
    elegidas = [r for r in filas if r["split"] == split]
    fotos = [transformar(Image.open(datos / r["ruta"]).convert("RGB")) for r in elegidas]
    y = [0 if r["clase"] == "correcta" else 1 for r in elegidas]
    return torch.stack(fotos), torch.tensor(y)

def entrenar_epoca(modelo, optimizador, x, y):
    modelo.train()
    for lote_x, lote_y in zip(x.split(32), y.split(32)):
        optimizador.zero_grad()
        nn.functional.cross_entropy(modelo(lote_x), lote_y).backward()
        optimizador.step()

def main():
    x_train, y_train = cargar("train")
    x_val, y_val = cargar("val")

    modelo = crear_cnn()
    modelo.load_state_dict(torch.load("modelos/cnn-taller.pt", weights_only=True))
    modelo.eval()
    with torch.inference_mode():
        print("Logits:", [[round(v, 4) for v in f] for f in modelo(x_val[:3]).tolist()])

    torch.save(modelo.state_dict(), "pesos_cnn.pt")
    print("state_dict:", list(modelo.state_dict()))

    optimizador = torch.optim.AdamW(modelo.parameters(), lr=0.003)
    planificador = torch.optim.lr_scheduler.StepLR(optimizador, step_size=1, gamma=0.5)
    entrenar_epoca(modelo, optimizador, x_train, y_train)
    planificador.step()

    modelo.eval()
    with torch.inference_mode():
        perdida_val = nn.functional.cross_entropy(modelo(x_val), y_val).item()

    torch.save({
        "epoca": 9,
        "modelo": modelo.state_dict(),
        "optimizador": optimizador.state_dict(),
        "planificador": planificador.state_dict(),
        "perdida_val": perdida_val,
        "clases": {"correcta": 0, "rayada": 1},
        "preprocesado": "RGB, ToImage, ToDtype(float32, scale=True)",
    }, "checkpoint_cnn.pt")

    for fichero in ("pesos_cnn.pt", "checkpoint_cnn.pt"):
        print(f"{fichero}: {Path(fichero).stat().st_size} bytes")
    print("\n")

    tres_clases = crear_cnn()
    tres_clases[7] = nn.Linear(16 * 8 * 8, 3)
    try:
        tres_clases.load_state_dict(torch.load("pesos_cnn.pt", weights_only=True))
    except RuntimeError as err:
        print(str(err).splitlines()[1].strip())

    entrenar_epoca(modelo, optimizador, x_train, y_train)
    torch.save(modelo.state_dict(), "referencia_epoca10.pt")

if __name__ == "__main__":
    main()
