"""Práctica 1: ajusta una recta con una relación nueva

Enunciado: Entrena un modelo lineal con SGD para aprender y = -2x + 5 y comprueba su predicción para x = 5.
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


def entrenar_recta():
    raise NotImplementedError("completa el bucle de entrenamiento con MSELoss y SGD")

def main() -> None:
    preparar_datos()
    modelo, inicial, final = entrenar_recta()
    assert final < inicial * 0.05, "La pérdida final debe ser mucho menor que la inicial."
    with torch.no_grad():
        prediccion = modelo(torch.tensor([[5.0]])).item()
    assert abs(prediccion - (-5.0)) < 0.25, f"La predicción para x=5 debe acercarse a -5, obtuvo {prediccion}."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
