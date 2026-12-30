"""Práctica 2: pooling válido después del encoder

Enunciado: Compara la salida de un encoder cuando se añaden tokens PAD al final y promedia solo posiciones válidas.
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


def salida_con_relleno():
    raise NotImplementedError("construye src_key_padding_mask y un promedio enmascarado")

def main() -> None:
    preparar_datos()
    original, extra = salida_con_relleno()
    assert original.shape == (2, 4), "El pooling debe devolver un vector de cuatro valores por secuencia."
    assert torch.allclose(original, extra, atol=0.00001), "El relleno adicional no debe cambiar la salida."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
