"""Práctica 1: una red con un buffer

Enunciado: Construye una red 2-4-1, registra una media fija y comprueba parámetros, buffers y forma de salida.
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


def crear_red() -> nn.Module:
    class Red(nn.Module):
        def __init__(self):
            super().__init__()
            self.oculta = nn.Linear(2, 4)
            self.salida = nn.Linear(4, 1)
            self.register_buffer("media", torch.tensor([1.0, 2.0]))
        def forward(self, entradas):
            return self.salida(torch.relu(self.oculta(entradas)))
    return Red()

def main() -> None:
    preparar_datos()
    modelo = crear_red()
    assert sum(parametro.numel() for parametro in modelo.parameters()) == 17, "La red 2-4-1 debe tener 17 parámetros."
    assert "media" in dict(modelo.named_buffers()), "La media debe aparecer como buffer."
    assert "media" in modelo.state_dict(), "El buffer persistente debe viajar en state_dict."
    with torch.no_grad():
        salida = modelo(torch.ones(3, 2))
    assert salida.shape == (3, 1), f"Forma de salida incorrecta: {tuple(salida.shape)}."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
