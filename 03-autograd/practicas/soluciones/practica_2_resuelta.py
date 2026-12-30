"""Práctica 2: gradientes por muestra con vmap

Enunciado: Calcula la derivada de (w*x + 1 - y)^2 para cada fila del lote sin promediar las muestras.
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


def gradientes_lote() -> torch.Tensor:
    from torch.func import grad, vmap
    w = torch.tensor(0.5)
    x = torch.tensor([1.0, 2.0])
    y = torch.tensor([3.0, 5.0])
    def perdida(peso, entrada, objetivo):
        return (peso * entrada + 1 - objetivo) ** 2
    return vmap(grad(perdida), in_dims=(None, 0, 0))(w, x, y)

def main() -> None:
    preparar_datos()
    gradiente = gradientes_lote()
    assert gradiente.shape == (2,), "Debe devolver un gradiente por muestra."
    assert torch.allclose(gradiente, torch.tensor([-3.0, -12.0])), f"Gradientes incorrectos: {gradiente.tolist()}."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
