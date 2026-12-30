# Chuleta: entrenamiento y evaluación

| Necesitas | Sintaxis |
|---|---|
| Clasificación con logits | `nn.CrossEntropyLoss()` y etiquetas `torch.long` |
| Regresión | `nn.MSELoss()` |
| Optimizador | `torch.optim.AdamW(modelo.parameters(), lr=...)` |
| Modo de entrenamiento | `modelo.train()` |
| Validación | `modelo.eval()` y `torch.inference_mode()` |
| Pérdida por muestra | `perdida_lote * len(etiquetas)` |
| F1 macro | `MulticlassF1Score(num_classes=..., average="macro")` |
| Mejor estado | `{nombre: valor.clone() for ...}` |

Pondera cada lote por su número real de muestras. Restaura el mejor `state_dict()` según validación y usa test solo para la medida final.
