# Plantilla: evaluador con informe

Pasa un modelo y un `DataLoader` a `evaluar()` para obtener pérdida, accuracy, F1 macro, matriz de confusión y número de muestras. El informe usa todas las muestras, no una media de métricas por lote.

Ejecuta sus pruebas desde la raíz con `uv run pytest tests/test_piezas.py`.
