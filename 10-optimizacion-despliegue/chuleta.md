# Chuleta: optimización y despliegue

| Necesitas | Sintaxis |
|---|---|
| Perfilar | `torch.profiler.profile()` y `key_averages()` |
| Compilar | `torch.compile(modelo)` |
| Precisión mixta | `torch.autocast(device_type=..., dtype=...)` |
| Guardar estado | `torch.save(modelo.state_dict(), ruta)` |
| Cargar con seguridad | `torch.load(ruta, map_location="cpu", weights_only=True)` |
| Exportar | `torch.export.export(modelo, (entrada,))` |
| Servir localmente | `LitAPI` con `setup` y `predict` |

Mide antes de optimizar y compara la salida después de compilar, exportar o cuantizar. Para un servicio local no necesitas una API de pago; usa respuestas falsas en las pruebas automáticas.
