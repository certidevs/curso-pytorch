"""Práctica 2: padding, longitudes y máscara

Enunciado: Codifica tres frases con un vocabulario fijo, rellena con pad_sequence y marca las posiciones válidas.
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


def apilar(textos: list[str], vocab: dict[str, int]):
    from torch.nn.utils.rnn import pad_sequence
    ids = [torch.tensor([vocab.get(palabra, 1) for palabra in texto.split()] or [1], dtype=torch.long) for texto in textos]
    longitudes = torch.tensor([len(secuencia) for secuencia in ids])
    relleno = pad_sequence(ids, batch_first=True, padding_value=0)
    mascara = torch.arange(relleno.shape[1]).unsqueeze(0) < longitudes.unsqueeze(1)
    return relleno, longitudes, mascara

def main() -> None:
    preparar_datos()
    vocab = {"aire": 2, "fresco": 3, "revisar": 4, "el": 5, "eje": 6, "y": 7, "motor": 8, "aviso": 9}
    relleno, longitudes, mascara = apilar(["aire fresco", "revisar el eje y el motor", "aviso desconocido"], vocab)
    assert relleno.shape == (3, 6), f"Forma incorrecta del lote: {tuple(relleno.shape)}."
    assert longitudes.tolist() == [2, 6, 2], "Las longitudes no respetan los tokens."
    assert mascara.sum(dim=1).tolist() == [2, 6, 2], "La máscara debe excluir el padding."
    assert relleno[2, 1].item() == 1, "Una palabra fuera del vocabulario debe usar UNK=1."
    assert torch.all(relleno[0, 2:] == 0), "Las posiciones posteriores a la longitud deben ser PAD=0."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
