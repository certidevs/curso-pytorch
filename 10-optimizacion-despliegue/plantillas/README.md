# Plantilla: cliente de inferencia

Usa `ClienteInferencia` para añadir reintentos y registro a una petición de inferencia. Inyecta `transporte_http("http://localhost:8000/predict")` para tu servicio o un transporte falso en las pruebas.

El cliente no guarda claves ni hace peticiones al importar el módulo. Ejecuta las pruebas desde la raíz con `uv run pytest tests/test_piezas.py`.
