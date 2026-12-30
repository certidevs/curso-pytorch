"""Práctica 2: LSTM con longitudes empaquetadas

Enunciado: Empaqueta dos secuencias de longitudes 2 y 3 y comprueba el estado final de una LSTM.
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


def estado_lstm():
    raise NotImplementedError("usa pack_padded_sequence con enforce_sorted=False")

def main() -> None:
    preparar_datos()
    oculto, celda = estado_lstm()
    assert oculto.shape == (1, 2, 4), f"Estado oculto incorrecto: {tuple(oculto.shape)}."
    assert celda.shape == (1, 2, 4), f"Estado de celda incorrecto: {tuple(celda.shape)}."
    assert torch.isfinite(oculto).all() and torch.isfinite(celda).all(), "Los estados deben ser finitos."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
