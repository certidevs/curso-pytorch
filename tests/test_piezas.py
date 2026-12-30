from __future__ import annotations

import importlib.util
import io
import logging
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

RAIZ = Path(__file__).resolve().parents[1]


def cargar(ruta: Path, nombre: str):
    especificacion = importlib.util.spec_from_file_location(nombre, ruta)
    modulo = importlib.util.module_from_spec(especificacion)
    assert especificacion.loader is not None
    especificacion.loader.exec_module(modulo)
    return modulo


def test_evaluador_reune_todos_los_lotes():
    modulo = cargar(RAIZ / "06-entrenamiento/plantillas/evaluador.py", "evaluador")
    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0], [3.0, 0.0], [2.0, 0.0]])
    etiquetas = torch.tensor([0, 1, 1, 0])

    class ModeloIdentidad(nn.Module):
        def forward(self, entradas):
            return entradas

    cargador = DataLoader(TensorDataset(logits, etiquetas), batch_size=3)
    informe = modulo.evaluar(ModeloIdentidad(), cargador)
    assert informe["muestras"] == 4
    assert abs(informe["accuracy"] - 0.75) < 0.000001
    assert abs(informe["f1_macro"] - 0.733333) < 0.000001
    assert informe["confusion"] == [[2, 0], [1, 1]]
    assert informe["loss"] > 0


def test_evaluador_rechaza_un_cargador_vacio():
    modulo = cargar(RAIZ / "06-entrenamiento/plantillas/evaluador.py", "evaluador_vacio")
    with pytest.raises(ValueError, match="no contiene muestras"):
        modulo.evaluar(nn.Identity(), [])


def test_cliente_reintenta_y_registra():
    modulo = cargar(
        RAIZ / "10-optimizacion-despliegue/plantillas/cliente_inferencia.py",
        "cliente_inferencia",
    )
    salida = io.StringIO()
    registro = logging.getLogger("prueba_cliente")
    registro.setLevel(logging.INFO)
    registro.addHandler(logging.StreamHandler(salida))

    class TransporteFalso:
        def __init__(self):
            self.llamadas = 0

        def __call__(self, entrada):
            self.llamadas += 1
            if self.llamadas < 3:
                raise ConnectionError("fallo temporal")
            return {"prediccion": [1, 0]}

    transporte = TransporteFalso()
    cliente = modulo.ClienteInferencia(transporte, reintentos=2, registro=registro)
    assert cliente.pedir({"entrada": [1.0]}) == {"prediccion": [1, 0]}
    assert transporte.llamadas == 3
    assert "intento 3" in salida.getvalue()


def test_cliente_propaga_el_ultimo_error():
    modulo = cargar(
        RAIZ / "10-optimizacion-despliegue/plantillas/cliente_inferencia.py",
        "cliente_inferencia_error",
    )

    def fallo(entrada):
        raise TimeoutError("tiempo agotado")

    cliente = modulo.ClienteInferencia(fallo, reintentos=1)
    with pytest.raises(TimeoutError, match="tiempo agotado"):
        cliente.pedir({})
