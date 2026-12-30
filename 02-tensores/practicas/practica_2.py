"""Práctica 2: Broadcasting y concatenación

Enunciado: Resta una referencia de cuatro valores a un lote y concatena el resultado con otra copia donde sumas uno a cada valor.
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


def transformar(lote: torch.Tensor, referencia: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("aplica broadcasting y torch.cat sin modificar el lote original")

def main() -> None:
    preparar_datos()
    lote = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    referencia = torch.tensor([10.0, 20.0, 30.0, 40.0])
    original = lote.clone()
    resultado = transformar(lote, referencia)
    assert resultado.shape == (4, 3, 4), "La concatenación debe duplicar el eje de lote."
    assert resultado[0, 0].tolist() == [-10.0, -19.0, -28.0, -37.0], "El broadcasting no resta la referencia por columna."
    assert resultado[2, 0].tolist() == [-9.0, -18.0, -27.0, -36.0], "La segunda parte debe sumar uno."
    assert torch.equal(lote, original), "La operación no debe modificar el lote de entrada."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
