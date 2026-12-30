"""Práctica 1: promedia por pieza antes de crear el dataset

Enunciado: Agrupa las tomas de sensores.csv por pieza y crea un TensorDataset con una media por pieza y partición.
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


def dataset_por_pieza(split: str):
    raise NotImplementedError("agrupa por pieza_id y devuelve también los identificadores")

def main() -> None:
    preparar_datos()
    train, ids_train = dataset_por_pieza("train")
    val, ids_val = dataset_por_pieza("val")
    test, ids_test = dataset_por_pieza("test")
    assert len(ids_train) == 144 and len(ids_val) == 48 and len(ids_test) == 48, "Revisa las particiones por pieza."
    assert train.tensors[0].shape == (144, 3), "Cada pieza debe aportar una media de tres sensores."
    assert not (set(ids_train) & set(ids_val)), "Una pieza no puede estar en train y val."
    assert not (set(ids_train) & set(ids_test)) and not (set(ids_val) & set(ids_test)), "Las particiones deben ser disjuntas."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
