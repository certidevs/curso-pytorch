"""Práctica 2: hook que se puede retirar

Enunciado: Registra un hook en ReLU, cuenta una ejecución y comprueba que remove detiene el contador.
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


def contar_activaciones() -> int:
    raise NotImplementedError("registra un forward hook y retira su handle")

def main() -> None:
    preparar_datos()
    assert contar_activaciones() == 1, "El hook debe contar la primera ejecución y no la posterior a remove."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
