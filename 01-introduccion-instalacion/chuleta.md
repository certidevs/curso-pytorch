# Chuleta: entorno y primer modelo

| Necesitas | Orden o sintaxis |
|---|---|
| Preparar el entorno | `uv sync` |
| Ejecutar un script | `uv run python archivo.py` |
| Repetir la inicialización | `torch.manual_seed(semilla)` |
| Crear una capa lineal | `nn.Linear(entradas, salidas)` |
| Medir el error cuadrático | `nn.MSELoss()` |
| Actualizar pesos | `optimizador.step()` |
| Borrar gradientes | `optimizador.zero_grad(set_to_none=True)` |
| Predecir sin grafo | `with torch.no_grad():` |

Usa `zero_grad()` antes de cada `backward()` y `step()` después. Comprueba que las formas de entradas y etiquetas coincidan antes de calcular la pérdida.
