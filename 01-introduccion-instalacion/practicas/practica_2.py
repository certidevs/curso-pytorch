"""Práctica 2: comprueba la semilla del modelo

Enunciado: Crea dos modelos con la misma semilla y uno con otra semilla; verifica qué parámetros se repiten.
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


def crear_modelo(semilla: int):
    raise NotImplementedError("fija la semilla antes de crear nn.Linear")

def main() -> None:
    preparar_datos()
    primero = crear_modelo(23)
    mismo = crear_modelo(23)
    otro = crear_modelo(24)
    for nombre, valor in primero.state_dict().items():
        assert torch.equal(valor, mismo.state_dict()[nombre]), f"La semilla no repite {nombre}."
    entrada = torch.tensor([[1.0, 2.0]])
    with torch.no_grad():
        salida_a = primero(entrada)
        salida_b = otro(entrada)
    assert not torch.allclose(salida_a, salida_b), "Dos semillas distintas deben producir una salida diferente aquí."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
