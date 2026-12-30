"""Evalúa un clasificador y devuelve un informe reutilizable con métricas."""
from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from torchmetrics.classification import MulticlassF1Score


@torch.inference_mode()
def evaluar(
    modelo: nn.Module,
    cargador: Iterable[tuple[torch.Tensor, torch.Tensor]],
    numero_clases: int = 2,
) -> dict[str, object]:
    """Calcula pérdida, accuracy, F1 macro y matriz de confusión por muestra."""
    if numero_clases < 2:
        raise ValueError("El número de clases debe ser al menos dos.")
    modelo.eval()
    criterio = nn.CrossEntropyLoss(reduction="sum")
    perdida_total = 0.0
    total = 0
    predicciones = []
    etiquetas_reales = []
    for entradas, etiquetas in cargador:
        logits = modelo(entradas)
        perdida_total += criterio(logits, etiquetas).item()
        total += len(etiquetas)
        predicciones.append(logits.argmax(dim=1).cpu())
        etiquetas_reales.append(etiquetas.cpu())
    if total == 0:
        raise ValueError("El cargador no contiene muestras.")
    predicciones = torch.cat(predicciones)
    etiquetas_reales = torch.cat(etiquetas_reales)
    metrica = MulticlassF1Score(num_classes=numero_clases, average="macro")
    metrica.update(predicciones, etiquetas_reales)
    confusion = torch.zeros(numero_clases, numero_clases, dtype=torch.long)
    for real, predicha in zip(etiquetas_reales.tolist(), predicciones.tolist(), strict=True):
        confusion[real, predicha] += 1
    return {
        "loss": perdida_total / total,
        "accuracy": (predicciones == etiquetas_reales).float().mean().item(),
        "f1_macro": metrica.compute().item(),
        "confusion": confusion.tolist(),
        "muestras": total,
    }
