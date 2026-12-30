"""Práctica 1: ajusta una recta con una relación nueva

Enunciado: Entrena un modelo lineal con SGD para aprender y = -2x + 5 y comprueba su predicción para x = 5.
"""
import os
from pathlib import Path

import torch
from torch import nn


def preparar_datos() -> None:
    for carpeta in (Path.cwd(), *Path.cwd().parents):
        if (carpeta / "datos" / "descargar.py").is_file():
            if not (Path.cwd() / "datos").is_dir():
                os.chdir(carpeta)
            return
    raise SystemExit("Ejecuta datos/descargar.py desde la raíz del repositorio.")


def entrenar_recta():
    torch.manual_seed(11)
    x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    y = -2 * x + 5
    modelo = nn.Linear(1, 1)
    optimizador = torch.optim.SGD(modelo.parameters(), lr=0.05)
    criterio = nn.MSELoss()
    with torch.no_grad():
        inicial = criterio(modelo(x), y).item()
    for _ in range(120):
        optimizador.zero_grad(set_to_none=True)
        criterio(modelo(x), y).backward()
        optimizador.step()
    with torch.no_grad():
        final = criterio(modelo(x), y).item()
    return modelo, inicial, final

def main() -> None:
    preparar_datos()
    modelo, inicial, final = entrenar_recta()
    assert final < inicial * 0.05, "La pérdida final debe ser mucho menor que la inicial."
    with torch.no_grad():
        prediccion = modelo(torch.tensor([[5.0]])).item()
    assert abs(prediccion - (-5.0)) < 0.25, f"La predicción para x=5 debe acercarse a -5, obtuvo {prediccion}."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
