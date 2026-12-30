"""Práctica 2: informe de clasificación

Enunciado: Calcula accuracy, F1 macro y matriz de confusión para cuatro predicciones conocidas.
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


def informe(logits: torch.Tensor, etiquetas: torch.Tensor) -> dict:
    from torchmetrics.classification import MulticlassF1Score
    predicciones = logits.argmax(dim=1)
    accuracy = (predicciones == etiquetas).float().mean().item()
    metrica = MulticlassF1Score(num_classes=2, average="macro")
    metrica.update(predicciones, etiquetas)
    confusion = torch.zeros(2, 2, dtype=torch.long)
    for real, predicha in zip(etiquetas.tolist(), predicciones.tolist(), strict=True):
        confusion[real, predicha] += 1
    return {"accuracy": accuracy, "f1_macro": metrica.compute().item(), "confusion": confusion}

def main() -> None:
    preparar_datos()
    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0], [3.0, 0.0], [2.0, 0.0]])
    etiquetas = torch.tensor([0, 1, 1, 0])
    resultado = informe(logits, etiquetas)
    assert abs(resultado["accuracy"] - 0.75) < 0.000001, "El accuracy debe ser 0.75."
    assert abs(resultado["f1_macro"] - 0.733333) < 0.000001, f"El F1 macro debe ser 0.733333, obtuvo {resultado['f1_macro']}."
    assert resultado["confusion"].tolist() == [[2, 0], [1, 1]], "La matriz de confusión no coincide."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
