"""Práctica 1: pérdida media por muestra

Enunciado: Combina dos lotes de tamaños distintas y comprueba que la pérdida ponderada coincide con el lote completo.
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


def perdida_ponderada(lotes: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    criterio = nn.CrossEntropyLoss()
    suma, total = 0.0, 0
    for logits, etiquetas in lotes:
        suma += criterio(logits, etiquetas).item() * len(etiquetas)
        total += len(etiquetas)
    return suma / total

def main() -> None:
    preparar_datos()
    lotes = [
        (torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]), torch.tensor([0, 1, 0])),
        (torch.tensor([[0.0, 2.0]]), torch.tensor([1])),
    ]
    resultado = perdida_ponderada(lotes)
    criterio = nn.CrossEntropyLoss()
    esperada = criterio(torch.cat([x for x, _ in lotes]), torch.cat([y for _, y in lotes])).item()
    assert abs(resultado - esperada) < 0.000001, f"Debe coincidir con el lote completo: {resultado} frente a {esperada}."
    media_simple = sum(criterio(x, y).item() for x, y in lotes) / len(lotes)
    assert abs(resultado - media_simple) > 0.000001, "La media simple de lotes no debe confundirse con la ponderada."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
