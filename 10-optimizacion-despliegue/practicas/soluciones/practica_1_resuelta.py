"""Práctica 1: reanudar un checkpoint

Enunciado: Guarda modelo y optimizador, carga una copia nueva y comprueba que el siguiente paso es idéntico.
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


def guardar_y_reanudar() -> bool:
    import tempfile
    from pathlib import Path
    torch.manual_seed(4)
    modelo = nn.Linear(1, 1)
    optimizador = torch.optim.SGD(modelo.parameters(), lr=0.1)
    x = torch.tensor([[1.0], [2.0]])
    y = torch.tensor([[2.0], [4.0]])
    criterio = nn.MSELoss()
    optimizador.zero_grad()
    criterio(modelo(x), y).backward()
    optimizador.step()
    with tempfile.TemporaryDirectory() as temporal:
        ruta = Path(temporal) / "checkpoint.pt"
        torch.save({"modelo": modelo.state_dict(), "optimizador": optimizador.state_dict()}, ruta)
        nuevo = nn.Linear(1, 1)
        nuevo_optimizador = torch.optim.SGD(nuevo.parameters(), lr=0.1)
        estado = torch.load(ruta, weights_only=True)
        nuevo.load_state_dict(estado["modelo"])
        nuevo_optimizador.load_state_dict(estado["optimizador"])
        with torch.no_grad():
            if not torch.allclose(modelo(x), nuevo(x)):
                return False
        for actual, opt in ((modelo, optimizador), (nuevo, nuevo_optimizador)):
            opt.zero_grad()
            criterio(actual(x), y).backward()
            opt.step()
        with torch.no_grad():
            return torch.allclose(modelo(x), nuevo(x))

def main() -> None:
    preparar_datos()
    assert guardar_y_reanudar(), "La copia recargada debe producir los mismos pesos y el mismo paso siguiente."


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as error:
        raise SystemExit(f"Práctica sin resolver: {error}") from error
