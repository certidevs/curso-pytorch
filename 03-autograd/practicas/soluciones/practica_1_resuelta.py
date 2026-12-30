"""Práctica 1: derivada de un cubo

Enunciado: Calcula con autograd la derivada de la suma de cubos para x = [1, 2, 3].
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


def gradiente_cubo() -> torch.Tensor:
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    (x ** 3).sum().backward()
    return x.grad

def main() -> None:
    preparar_datos()
    gradiente = gradiente_cubo()
    assert gradiente is not None, "Debe existir un gradiente para x."
    assert torch.allclose(gradiente, torch.tensor([3.0, 12.0, 27.0])), f"Derivada incorrecta: {gradiente.tolist()}."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
