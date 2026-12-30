import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

AQUI = Path(__file__).resolve().parent
DATOS = AQUI / "datos"
PESOS = AQUI / "modelos/cnn-taller.pt"
CLASES = {"correcta": 0, "rayada": 1}
SEMILLA = 1701
EPOCAS = 8
A_DECIMALES = v2.ToDtype(torch.float32, scale=True)


class Fotos(Dataset):
    def __init__(self, split: str):
        with (DATOS / "imagenes.csv").open(encoding="utf-8", newline="") as f:
            self.filas = [fila for fila in csv.DictReader(f) if fila["split"] == split]

    def __len__(self) -> int:
        return len(self.filas)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        fila = self.filas[i]
        foto = decode_image(str(DATOS / fila["ruta"]), ImageReadMode.RGB)
        return A_DECIMALES(foto), CLASES[fila["clase"]]


def crear_cnn() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 8 * 8, 2),
    )


@torch.inference_mode()
def evaluar(modelo: nn.Module, fotos: DataLoader) -> tuple[float, int]:
    modelo.eval()
    perdida, aciertos = 0.0, 0
    for x, y in fotos:
        logits = modelo(x)
        perdida += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        aciertos += (logits.argmax(1) == y).sum().item()
    return perdida / len(fotos.dataset), aciertos


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(SEMILLA)
    modelo = crear_cnn()
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=0.003, weight_decay=0)
    train = DataLoader(Fotos("train"), 32, shuffle=True, generator=torch.Generator().manual_seed(SEMILLA))
    val, test = DataLoader(Fotos("val"), 32), DataLoader(Fotos("test"), 32)

    mejor, pesos = float("inf"), {}
    for epoca in range(1, EPOCAS + 1):
        modelo.train()
        for x, y in train:
            optimizador.zero_grad()
            nn.functional.cross_entropy(modelo(x), y).backward()
            optimizador.step()
        perdida, aciertos = evaluar(modelo, val)
        if perdida < mejor:
            mejor, pesos = perdida, {nombre: x.clone() for nombre, x in modelo.state_dict().items()}

    modelo.load_state_dict(pesos)
    PESOS.parent.mkdir(exist_ok=True)
    torch.save(pesos, PESOS)


if __name__ == "__main__":
    main()
