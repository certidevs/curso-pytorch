# Prácticas del módulo 10. Optimización, rendimiento y despliegue

Dos prácticas nuevas para practicar reanudar checkpoints y comprobar exportación. Son distintas de los ejemplos y de los retos del curso.

| Práctica | Qué resuelve |
|---|---|
| `practica_1.py` | El primer ejercicio con comprobaciones al final. |
| `practica_2.py` | El segundo ejercicio con comprobaciones al final. |

El enunciado está al principio de cada fichero. Rellena las funciones donde pone `raise NotImplementedError` y ejecuta las comprobaciones:

```bash
uv run python 10-optimizacion-despliegue/practicas/practica_1.py
uv run python 10-optimizacion-despliegue/practicas/practica_2.py
```

Mientras queden funciones sin resolver, el script termina con `Práctica sin resolver` y un mensaje que indica qué falta.
Las soluciones están en `soluciones/` y también se pueden ejecutar:

```bash
uv run python 10-optimizacion-despliegue/practicas/soluciones/practica_1_resuelta.py
uv run python 10-optimizacion-despliegue/practicas/soluciones/practica_2_resuelta.py
```

Las soluciones no llaman a ninguna API de pago. Los datos se descargan con `uv run python datos/descargar.py` desde la raíz.
