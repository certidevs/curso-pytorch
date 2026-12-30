"""Práctica 1: formas NCHW después de Conv2d y pooling

Enunciado: Pasa un lote de dos imágenes de 8x8 por una convolución con padding y después por MaxPool2d.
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


def formas() -> tuple[tuple[int, ...], tuple[int, ...]]:
    entrada = torch.randn(2, 1, 8, 8)
    convolucion = nn.Conv2d(1, 2, kernel_size=3, padding=1)
    pooling = nn.MaxPool2d(2)
    with torch.no_grad():
        activacion = convolucion(entrada)
        reducida = pooling(activacion)
    return tuple(activacion.shape), tuple(reducida.shape)

def main() -> None:
    preparar_datos()
    conv, pool = formas()
    assert conv == (2, 2, 8, 8), f"Conv2d debe conservar el tamaño, obtuvo {conv}."
    assert pool == (2, 2, 4, 4), f"MaxPool2d debe reducir alto y ancho, obtuvo {pool}."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
