# Chuleta: tensores

| Operación | Sintaxis |
|---|---|
| Crear desde datos | `torch.tensor(datos, dtype=torch.float32)` |
| Copiar un array de NumPy | `torch.from_numpy(array)` |
| Ceros, unos y secuencia | `torch.zeros(...)`, `torch.ones(...)`, `torch.arange(...)` |
| Forma y tipo | `tensor.shape`, `tensor.dtype`, `tensor.device` |
| Cambiar forma | `tensor.reshape(...)` o `tensor.view(...)` |
| Broadcasting | `lote - referencia` |
| Concatenar | `torch.cat([a, b], dim=0)` |
| Mover dispositivo | `tensor.to(device)` |

Usa `reshape()` cuando `view()` no pueda trabajar con la vista. Convierte con `float()` antes de pasar cadenas de CSV a un tensor numérico.
