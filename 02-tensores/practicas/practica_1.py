"""Práctica 1: resume las tomas de otra pieza

Enunciado: Lee PZ-002 de sensores.csv, ordena sus tomas y calcula la media de cada sensor sin mezclar la etiqueta.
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


def leer_pieza():
    raise NotImplementedError("convierte las columnas numéricas a float y la etiqueta a long")

def main() -> None:
    preparar_datos()
    x, y = leer_pieza()
    assert x.shape == (3, 3), f"Se esperaban tres tomas por tres sensores, obtuvo {tuple(x.shape)}."
    assert x.dtype == torch.float32 and y.dtype == torch.long, "Revisa los dtype de entradas y etiquetas."
    media = x.mean(dim=0)
    esperada = torch.tensor([62.159333, 2.074333, 98.308667])
    assert torch.allclose(media, esperada, atol=0.0001), f"La media no coincide: {media.tolist()}."
    assert y.tolist() == [1, 1, 1], "La etiqueta debe conservarse en una columna aparte."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
