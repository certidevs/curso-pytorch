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
    from torch.nn import functional as F
    torch.manual_seed(9)
    embedding = nn.Embedding(20, 4, padding_idx=0)
    capa = nn.TransformerEncoderLayer(4, 2, dim_feedforward=8, dropout=0.0, batch_first=True)
    encoder = nn.TransformerEncoder(capa, 1, enable_nested_tensor=False)
    encoder.eval()
    ids = torch.tensor([[2, 3, 0], [4, 5, 6]])
    longitudes = torch.tensor([2, 3])
    def pasar(secuencia):
        posiciones = torch.arange(secuencia.shape[1])
        valido = posiciones.unsqueeze(0) < longitudes.unsqueeze(1)
        with torch.inference_mode():
            salida = encoder(embedding(secuencia), src_key_padding_mask=~valido)
        return (salida * valido.unsqueeze(-1)).sum(1) / valido.sum(1, keepdim=True)
    original = pasar(ids)
    extra = pasar(F.pad(ids, (0, 2), value=0))
    return original, extra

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
