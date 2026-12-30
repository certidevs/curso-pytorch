"""Cliente de inferencia con reintentos y registro, sin llamadas automáticas a APIs.

Inyecta un transporte para probarlo con respuestas falsas o conéctalo a tu
servicio LitServe con `transporte_http`.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

Transporte = Callable[[dict[str, Any]], dict[str, Any]]


def transporte_http(url: str, timeout: float = 30.0) -> Transporte:
    """Devuelve un transporte JSON para una URL de inferencia."""
    def enviar(entrada: dict[str, Any]) -> dict[str, Any]:
        peticion = urllib.request.Request(
            url,
            data=json.dumps(entrada).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(peticion, timeout=timeout) as respuesta:
                resultado = json.load(respuesta)
        except urllib.error.URLError as error:
            raise ConnectionError(str(error)) from error
        if not isinstance(resultado, dict):
            raise TypeError("El servicio debe devolver un objeto JSON.")
        return resultado
    return enviar


class ClienteInferencia:
    """Reintenta peticiones transitorias y deja un registro de cada intento."""

    def __init__(
        self,
        transporte: Transporte,
        reintentos: int = 2,
        espera: float = 0.0,
        registro: logging.Logger | None = None,
    ) -> None:
        if reintentos < 0:
            raise ValueError("Los reintentos no pueden ser negativos.")
        self.transporte = transporte
        self.reintentos = reintentos
        self.espera = espera
        self.registro = registro or logging.getLogger("cliente_inferencia")

    def pedir(self, entrada: dict[str, Any]) -> dict[str, Any]:
        """Devuelve la respuesta o propaga el último error de conexión."""
        for intento in range(self.reintentos + 1):
            try:
                respuesta = self.transporte(entrada)
                if not isinstance(respuesta, dict):
                    raise TypeError("El transporte debe devolver un diccionario.")
                self.registro.info("Petición resuelta en el intento %d.", intento + 1)
                return respuesta
            except (ConnectionError, TimeoutError) as error:
                self.registro.warning(
                    "Petición fallida en el intento %d: %s; reintenta si quedan intentos.",
                    intento + 1,
                    error,
                )
                if intento == self.reintentos:
                    raise
                if self.espera:
                    time.sleep(self.espera)
        raise RuntimeError("No se pudo completar la petición.")
