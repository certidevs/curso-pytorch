"""Práctica 1: padding en un embedding

Enunciado: Crea un nn.Embedding con padding_idx=0 y comprueba que el relleno no recibe gradiente.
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


def embedding_con_padding():
    embedding = nn.Embedding(10, 4, padding_idx=0)
    ids = torch.tensor([[0, 2, 3], [0, 4, 0]])
    salida = embedding(ids)
    salida.sum().backward()
    return embedding, salida

def main() -> None:
    preparar_datos()
    embedding, salida = embedding_con_padding()
    assert salida.shape == (2, 3, 4), "La salida debe conservar lote, secuencia y dimensión."
    assert torch.all(embedding.weight[0] == 0), "El vector PAD debe permanecer a cero."
    assert torch.all(embedding.weight.grad[0] == 0), "PAD no debe recibir gradiente."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
