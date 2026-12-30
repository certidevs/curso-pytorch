# curso-pytorch

Código, datos y prácticas del curso **Deep learning con PyTorch** de [CertiDevs](https://campus.certidevs.com/catalogo/cursos/certificado-completo-pytorch).

Este repositorio reúne el material de trabajo del curso: los scripts y cuadernos de cada lección, los datos descargables, prácticas nuevas y plantillas para reutilizar. **No sustituye al curso**: las explicaciones, las capturas, los diagramas y los retos evaluables están en el campus.

## Cómo empezar

Necesitas [uv](https://docs.astral.sh/uv/) y, si quieres abrir los cuadernos, [VS Code](https://code.visualstudio.com/) con las extensiones de Python y Jupyter. Desde la raíz del repositorio:

```bash
uv sync
uv run python datos/descargar.py
```

Abre la carpeta de una lección en VS Code y selecciona el Python del entorno del repositorio como kernel. Ejecuta el cuaderno de arriba abajo. Los datos no se suben: `descargar.py` los descarga y los copia a las carpetas de lección y práctica.

## Qué hay dentro

| Módulo | Lecciones | Carpeta |
|---|---:|---|
| 1. Introducción, instalación y primer modelo | 5 | [`01-introduccion-instalacion`](01-introduccion-instalacion/) |
| 2. Tensores | 4 | [`02-tensores`](02-tensores/) |
| 3. Autograd | 4 | [`03-autograd`](03-autograd/) |
| 4. Redes neuronales | 5 | [`04-redes-neuronales`](04-redes-neuronales/) |
| 5. Datos | 4 | [`05-datos`](05-datos/) |
| 6. Entrenamiento | 6 | [`06-entrenamiento`](06-entrenamiento/) |
| 7. Redes convolucionales y visión artificial | 4 | [`07-cnn`](07-cnn/) |
| 8. Redes recurrentes y secuencias | 3 | [`08-rnn`](08-rnn/) |
| 9. Atención y Transformers | 2 | [`09-transformers`](09-transformers/) |
| 10. Optimización, rendimiento y despliegue | 10 | [`10-optimizacion-despliegue`](10-optimizacion-despliegue/) |

Cada lección tiene su carpeta `NN-nombre`, un `README.md` y el código en el formato que utiliza la lección. Los cuadernos no guardan salidas. Las carpetas de terminal conservan los ficheros completos y `ordenes.sh` con las órdenes en orden.

## Lecciones y carpetas

| Módulo | Lección | Carpeta y material |
|---|---|---|
| 1 | Introducción a PyTorch | [`01-introduccion-instalacion/01-introduccion`](01-introduccion-instalacion/01-introduccion/): `analisis.ipynb` y scripts |
| 1 | Instalación de PyTorch | [`01-introduccion-instalacion/02-instalacion`](01-introduccion-instalacion/02-instalacion/): `instalar-pytorch.ipynb` y scripts |
| 1 | Del Machine Learning clásico al Deep Learning | [`01-introduccion-instalacion/03-del-ml-clasico-al-deep-learning`](01-introduccion-instalacion/03-del-ml-clasico-al-deep-learning/): `analisis.ipynb` |
| 1 | Primer modelo lineal con PyTorch | [`01-introduccion-instalacion/04-primer-modelo-lineal`](01-introduccion-instalacion/04-primer-modelo-lineal/): `analisis.ipynb` |
| 1 | Reproducibilidad en CPU | [`01-introduccion-instalacion/05-reproducibilidad`](01-introduccion-instalacion/05-reproducibilidad/): `analisis.ipynb` |
| 2 | Creación de tensores | [`02-tensores/01-creacion-tensores`](02-tensores/01-creacion-tensores/): `creacion_tensores.ipynb` |
| 2 | Operaciones con tensores | [`02-tensores/02-operaciones-tensores`](02-tensores/02-operaciones-tensores/): `operaciones_tensores.ipynb` |
| 2 | Dispositivos y aceleración GPU | [`02-tensores/03-dispositivos-gpu`](02-tensores/03-dispositivos-gpu/): `dispositivos_gpu.ipynb` |
| 2 | Tipos de datos y gestión de memoria | [`02-tensores/04-tipos-datos-memoria`](02-tensores/04-tipos-datos-memoria/): `tipos_datos_memoria.ipynb` |
| 3 | Grafos computacionales y autograd | [`03-autograd/01-autograd-grafos-computacionales`](03-autograd/01-autograd-grafos-computacionales/): `autograd_grafos.ipynb` |
| 3 | Cálculo de gradientes | [`03-autograd/02-calculo-gradientes`](03-autograd/02-calculo-gradientes/): `calculo_gradientes.ipynb` |
| 3 | Funciones autograd personalizadas | [`03-autograd/03-funciones-autograd-personalizadas`](03-autograd/03-funciones-autograd-personalizadas/): `funciones_autograd.ipynb` |
| 3 | Gradientes por muestra con torch.func | [`03-autograd/04-gradientes-por-muestra`](03-autograd/04-gradientes-por-muestra/): `gradientes_por_muestra.ipynb` |
| 4 | nn.Module y parámetros registrados | [`04-redes-neuronales/01-nn-module`](04-redes-neuronales/01-nn-module/): `nn_module.ipynb` |
| 4 | Capas y funciones de activación | [`04-redes-neuronales/02-capas-activaciones`](04-redes-neuronales/02-capas-activaciones/): `capas_activaciones.ipynb` |
| 4 | Modelos personalizados | [`04-redes-neuronales/03-modelo-personalizado`](04-redes-neuronales/03-modelo-personalizado/): `modelo_personalizado.ipynb` |
| 4 | Inicialización de pesos y hooks | [`04-redes-neuronales/04-inicializacion-hooks`](04-redes-neuronales/04-inicializacion-hooks/): `inicializacion_hooks.ipynb` |
| 4 | Buffers con estadísticas de los sensores | [`04-redes-neuronales/05-buffers-modelo`](04-redes-neuronales/05-buffers-modelo/): `buffers_modelo.ipynb` |
| 5 | Dataset y DataLoader | [`05-datos/01-dataset-dataloader`](05-datos/01-dataset-dataloader/): `dataset_dataloader.ipynb` |
| 5 | Transformaciones de imágenes con v2 | [`05-datos/02-transforms-pipelines`](05-datos/02-transforms-pipelines/): `transforms_piezas.ipynb` |
| 5 | Datasets integrados y partición de datos | [`05-datos/03-datasets-torchvision`](05-datos/03-datasets-torchvision/): `datasets_torchvision.ipynb` |
| 5 | Lotes con partes de distinta longitud | [`05-datos/04-lotes-longitud-variable`](05-datos/04-lotes-longitud-variable/): `lotes_longitud_variable.ipynb` |
| 6 | Funciones de pérdida y optimizadores | [`06-entrenamiento/01-funciones-perdida-optimizadores`](06-entrenamiento/01-funciones-perdida-optimizadores/): `funciones_perdida.ipynb` |
| 6 | Bucle de entrenamiento y validación | [`06-entrenamiento/02-bucle-entrenamiento`](06-entrenamiento/02-bucle-entrenamiento/): `bucle_entrenamiento.ipynb` |
| 6 | Métricas de evaluación | [`06-entrenamiento/03-metricas-evaluacion`](06-entrenamiento/03-metricas-evaluacion/): `metricas_evaluacion.ipynb` |
| 6 | Técnicas de regularización | [`06-entrenamiento/04-regularizacion-tecnicas`](06-entrenamiento/04-regularizacion-tecnicas/): `regularizacion_tecnicas.ipynb` |
| 6 | Clasificación de sensores con un MLP | [`06-entrenamiento/05-clasificacion-tabular`](06-entrenamiento/05-clasificacion-tabular/): `clasificacion_tabular.ipynb` |
| 6 | Lightning: entrenar sin repetir el bucle | [`06-entrenamiento/06-lightning-entrenamiento`](06-entrenamiento/06-lightning-entrenamiento/): `lightning_entrenamiento.ipynb` |
| 7 | Capas convolucionales y pooling | [`07-cnn/01-capas-convolucionales`](07-cnn/01-capas-convolucionales/): `capas_convolucionales.ipynb` |
| 7 | Clasificación de imágenes con CNN | [`07-cnn/02-clasificacion-imagenes`](07-cnn/02-clasificacion-imagenes/): `clasificacion_imagenes.ipynb` |
| 7 | Arquitecturas CNN modernas | [`07-cnn/03-arquitecturas-cnn-modernas`](07-cnn/03-arquitecturas-cnn-modernas/): `arquitecturas_cnn.ipynb` |
| 7 | Transfer learning y modelos preentrenados | [`07-cnn/04-transfer-learning`](07-cnn/04-transfer-learning/): `transfer_learning.ipynb` |
| 8 | RNN, LSTM y GRU | [`08-rnn/01-rnn-lstm-gru`](08-rnn/01-rnn-lstm-gru/): `rnn_lstm_gru.ipynb` |
| 8 | Embeddings y representaciones de texto | [`08-rnn/02-embeddings-representaciones`](08-rnn/02-embeddings-representaciones/): `embeddings_representaciones.ipynb` |
| 8 | Procesamiento de texto con redes recurrentes | [`08-rnn/03-procesamiento-texto`](08-rnn/03-procesamiento-texto/): `procesamiento_texto_rnn.ipynb` |
| 9 | Atención: cada elemento mira a los demás | [`09-transformers/01-atencion-scaled-dot-product`](09-transformers/01-atencion-scaled-dot-product/): `atencion_scaled_dot_product.ipynb` |
| 9 | Un Transformer pequeño para clasificar | [`09-transformers/02-transformer-clasificador-secuencias`](09-transformers/02-transformer-clasificador-secuencias/): `transformer_clasificador_secuencias.ipynb` |
| 10 | Perfilar un modelo con PyTorch Profiler | [`10-optimizacion-despliegue/01-perfilar-modelo`](10-optimizacion-despliegue/01-perfilar-modelo/): `perfilar_cnn.py`, `perfilar_lectura.py` |
| 10 | torch.compile y compilación de modelos | [`10-optimizacion-despliegue/02-torch-compile`](10-optimizacion-despliegue/02-torch-compile/): `compile_bench.py`, `compile_error.py` |
| 10 | Entrenamiento con precisión mixta | [`10-optimizacion-despliegue/03-mixed-precision`](10-optimizacion-despliegue/03-mixed-precision/): `amp_bf16.py`, `amp_fp16_scaler.py` |
| 10 | Guardar y cargar pesos y checkpoints | [`10-optimizacion-despliegue/04-guardar-cargar-modelos`](10-optimizacion-despliegue/04-guardar-cargar-modelos/): `cargar_modelo.py`, `guardar_modelo.py` |
| 10 | Exportar a ONNX con lote dinámico | [`10-optimizacion-despliegue/05-exportar-onnx`](10-optimizacion-despliegue/05-exportar-onnx/): `exportar_onnx.py`, `onnx_fijo_error.py` |
| 10 | Servir un modelo con LitServe | [`10-optimizacion-despliegue/06-servir-modelo-litserve`](10-optimizacion-despliegue/06-servir-modelo-litserve/): `cliente_taller.py`, `servidor_taller.py` |
| 10 | Entrenamiento distribuido con DDP | [`10-optimizacion-despliegue/07-distribuido-basico`](10-optimizacion-despliegue/07-distribuido-basico/): `ddp_sin_sampler.py`, `ddp_taller.py` |
| 10 | FSDP2: repartir los parámetros | [`10-optimizacion-despliegue/08-fsdp2-torchao-lightning-executorch`](10-optimizacion-despliegue/08-fsdp2-torchao-lightning-executorch/): `fsdp2_taller.py` |
| 10 | Cuantización de pesos con TorchAO | [`10-optimizacion-despliegue/09-cuantizacion-torchao`](10-optimizacion-despliegue/09-cuantizacion-torchao/): `cuantizar_sin_copia.py`, `cuantizar_torchao.py` |
| 10 | ExecuTorch: inferencia desde un .pte | [`10-optimizacion-despliegue/10-executorch-dispositivo`](10-optimizacion-despliegue/10-executorch-dispositivo/): `executorch_taller.py` |

## Prácticas, chuletas y plantillas

Cada módulo tiene dos prácticas nuevas con enunciado al principio y comprobaciones al final. Las plantillas fallan con `Práctica sin resolver` hasta que las resuelves; las soluciones están en `practicas/soluciones/`.

| Módulo | Prácticas | Chuleta | Extras |
|---|---|---|---|
| 1. Introducción, instalación y primer modelo | [`practicas/`](01-introduccion-instalacion/practicas/) | [`chuleta.md`](01-introduccion-instalacion/chuleta.md) | Sin extras |
| 2. Tensores | [`practicas/`](02-tensores/practicas/) | [`chuleta.md`](02-tensores/chuleta.md) | Sin extras |
| 3. Autograd | [`practicas/`](03-autograd/practicas/) | [`chuleta.md`](03-autograd/chuleta.md) | Sin extras |
| 4. Redes neuronales | [`practicas/`](04-redes-neuronales/practicas/) | [`chuleta.md`](04-redes-neuronales/chuleta.md) | Sin extras |
| 5. Datos | [`practicas/`](05-datos/practicas/) | [`chuleta.md`](05-datos/chuleta.md) | Sin extras |
| 6. Entrenamiento | [`practicas/`](06-entrenamiento/practicas/) | [`chuleta.md`](06-entrenamiento/chuleta.md) | [`plantillas/`](06-entrenamiento/plantillas/) |
| 7. Redes convolucionales y visión artificial | [`practicas/`](07-cnn/practicas/) | [`chuleta.md`](07-cnn/chuleta.md) | Sin extras |
| 8. Redes recurrentes y secuencias | [`practicas/`](08-rnn/practicas/) | [`chuleta.md`](08-rnn/chuleta.md) | Sin extras |
| 9. Atención y Transformers | [`practicas/`](09-transformers/practicas/) | [`chuleta.md`](09-transformers/chuleta.md) | Sin extras |
| 10. Optimización, rendimiento y despliegue | [`practicas/`](10-optimizacion-despliegue/practicas/) | [`chuleta.md`](10-optimizacion-despliegue/chuleta.md) | [`plantillas/`](10-optimizacion-despliegue/plantillas/) |

Las plantillas de `06-entrenamiento` incluyen un evaluador con informe y las de `10-optimizacion-despliegue` un cliente de inferencia con reintentos y registro. Sus pruebas están en `tests/test_piezas.py`.

## Coste de los ejemplos

Ningún ejemplo usa una API de pago: el gasto de saldo de API es 0. `transfer-learning` puede descargar pesos públicos la primera vez, sin coste de saldo; `servir-modelo-litserve` usa HTTP local. Las pruebas automáticas usan respuestas escritas a mano y un cliente falso, nunca una API.

## Comprobaciones

```bash
uv run pytest
uv run python comprobar.py
uv run python comprobar.py --cuadernos
```

La última orden ejecuta también los cuadernos y prepara los pesos de visión. Para las lecciones de despliegue instala el grupo adicional con `uv sync --group despliegue`; algunos ejemplos distribuidos o de dispositivo necesitan WSL 2 en Windows, como indica el curso.

## El curso

Consulta el [curso de PyTorch](https://campus.certidevs.com/catalogo/cursos/certificado-completo-pytorch) para las explicaciones y la evaluación.
