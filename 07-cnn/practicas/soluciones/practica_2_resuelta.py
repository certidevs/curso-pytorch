"""Práctica 2: congelar el backbone de MobileNet

Enunciado: Prepara MobileNet sin descargar pesos, congela todos los parámetros y deja entrenable solo la cabeza de dos clases.
"""
import os
from pathlib import Path

import torch
from torch import nn


def preparar_datos() -> None:
    for carpeta in (Path.cwd(), *Path.cwd().parents):
        if (carpeta / "datos" / "descargar.py").is_file():
            if not (Path.cwd() / "datos").is_dir():
                os.chdir(carpeta)
            return
    raise SystemExit("Ejecuta datos/descargar.py desde la raíz del repositorio.")


def preparar_transfer() -> nn.Module:
    from torchvision.models import mobilenet_v3_small
    modelo = mobilenet_v3_small(weights=None)
    for parametro in modelo.parameters():
        parametro.requires_grad = False
    cabeza = nn.Linear(modelo.classifier[-1].in_features, 2)
    for parametro in cabeza.parameters():
        parametro.requires_grad = True
    modelo.classifier[-1] = cabeza
    modelo.eval()
    return modelo

def main() -> None:
    preparar_datos()
    modelo = preparar_transfer()
    assert modelo.classifier[-1].out_features == 2, "La cabeza debe tener dos salidas."
    entrenables = {id(parametro) for parametro in modelo.classifier[-1].parameters()}
    assert all(parametro.requires_grad == (id(parametro) in entrenables) for parametro in modelo.parameters()), "Solo la cabeza debe quedar entrenable."
    assert all(parametro.requires_grad for parametro in modelo.classifier[-1].parameters()), "La cabeza debe quedar entrenable."
    with torch.no_grad():
        salida = modelo(torch.randn(1, 3, 32, 32))
    assert salida.shape == (1, 2), f"Salida incorrecta: {tuple(salida.shape)}."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
