# Chuleta: CNN y transfer learning

| Necesitas | Sintaxis |
|---|---|
| Lote de imágenes | forma NCHW: `(lote, canales, alto, ancho)` |
| Convolución | `nn.Conv2d(canales, filtros, kernel_size, padding=...)` |
| Pooling | `nn.MaxPool2d(2)` |
| Conservar tamaño | kernel impar, `stride=1` y `padding=kernel_size // 2` |
| Pesos preentrenados | `models.mobilenet_v3_small(weights=...)` |
| Transformaciones de los pesos | `pesos.transforms()` |
| Congelar backbone | `parametro.requires_grad = False` |

Comprueba las formas después de cada capa. En transfer learning, decide qué parámetros entrenan y pon el backbone en `eval()` si congelas sus estadísticas.
