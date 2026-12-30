"""Práctica 2: paridad con torch.export

Enunciado: Exporta una red pequeña y comprueba que el módulo exportado da la misma salida que el original.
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


def exportar_y_comprobar():
    raise NotImplementedError("exporta el modelo y evalúa el artefacto con el mismo lote")

def main() -> None:
    preparar_datos()
    esperado, real = exportar_y_comprobar()
    assert esperado.shape == (2, 2), "La salida esperada debe tener dos clases por muestra."
    torch.testing.assert_close(real, esperado, rtol=0.00001, atol=0.00001)


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
