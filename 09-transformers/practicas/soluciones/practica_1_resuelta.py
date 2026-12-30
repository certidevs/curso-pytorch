"""Práctica 1: máscara booleana de atención

Enunciado: Usa scaled_dot_product_attention con True para posiciones permitidas y compara con una clave y un valor únicos.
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


def atencion_mascarada():
    from torch.nn.functional import scaled_dot_product_attention
    q = torch.tensor([[[[1.0, 0.0]]]])
    k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    v = torch.tensor([[[[2.0, 0.0], [10.0, 0.0]]]])
    mascara = torch.tensor([[[[True, False]]]])
    salida = scaled_dot_product_attention(q, k, v, attn_mask=mascara)
    referencia = scaled_dot_product_attention(q, k[..., :1, :], v[..., :1, :])
    return salida, referencia

def main() -> None:
    preparar_datos()
    salida, referencia = atencion_mascarada()
    assert salida.shape == (1, 1, 1, 2), "La atención debe conservar la forma de la consulta."
    assert torch.allclose(salida, referencia), "La posición mascarada no debe contribuir al resultado."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
