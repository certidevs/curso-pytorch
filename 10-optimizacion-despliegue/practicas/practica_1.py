"""Práctica 1: reanudar un checkpoint

Enunciado: Guarda modelo y optimizador, carga una copia nueva y comprueba que el siguiente paso es idéntico.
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


def guardar_y_reanudar() -> bool:
    raise NotImplementedError("guarda state_dict de modelo y optimizador y recárgalos")

def main() -> None:
    preparar_datos()
    assert guardar_y_reanudar(), "La copia recargada debe producir los mismos pesos y el mismo paso siguiente."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
