# Chuleta: datos

| Necesitas | Sintaxis |
|---|---|
| Dataset propia | hereda de `Dataset` e implementa `__len__` y `__getitem__` |
| Lotes | `DataLoader(dataset, batch_size=32, shuffle=True)` |
| Subconjunto | `Subset(dataset, indices)` |
| Transformaciones de imagen | `v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])` |
| Secuencias desiguales | `pad_sequence(secuencias, batch_first=True, padding_value=0)` |
| Máscara de padding | `posiciones < longitudes.unsqueeze(1)` |

Ajusta las transformaciones y el vocabulario solo con `train`. Guarda el mapa de clases y separa las piezas, no las filas sueltas, entre particiones.
