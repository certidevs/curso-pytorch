import argparse
import csv
from pathlib import Path

import torch
from torch import nn


def ajustar():
    torch.set_num_threads(1)  # un solo hilo, para que las cifras se repitan
    with Path("datos/calibracion.csv").open(encoding="utf-8", newline="") as fichero:
        patrones = list(csv.DictReader(fichero))

    ajustes = torch.tensor(
        [[float(p["ajuste_mm"])] for p in patrones], dtype=torch.float32
    )
    variaciones = torch.tensor(
        [[float(p["variacion_diametro_mm"])] for p in patrones], dtype=torch.float32
    )

    torch.manual_seed(1701)  # el modelo empieza siempre con los mismos valores
    modelo = nn.Linear(1, 1)
    perdida = nn.MSELoss()
    optimizador = torch.optim.SGD(modelo.parameters(), lr=0.15)
    perdida_inicial = perdida(modelo(ajustes), variaciones).item()

    for _ in range(60):
        optimizador.zero_grad()
        error = perdida(modelo(ajustes), variaciones)
        error.backward()
        optimizador.step()

    with torch.no_grad():
        perdida_final = perdida(modelo(ajustes), variaciones).item()
    return patrones, ajustes, variaciones, modelo, perdida_inicial, perdida_final


def main():
    parser = argparse.ArgumentParser(description="Estima el cambio del diámetro")
    parser.add_argument("--ajuste", type=float, required=True, help="ajuste en mm")
    args = parser.parse_args()

    patrones, ajustes, variaciones, modelo, inicial, final = ajustar()
    with torch.no_grad():
        estimacion = modelo(torch.tensor([[args.ajuste]])).item()

    print(f"Patrones leídos: {len(patrones)}")
    print(f"Formas: {tuple(ajustes.shape)} y {tuple(variaciones.shape)}")
    print(f"Tipo: {ajustes.dtype}")
    print(f"Pérdida MSE: {inicial:.6f} al empezar, {final:.6f} mm² al acabar")
    for p in patrones:
        if float(p["ajuste_mm"]) == args.ajuste:
            medida = p["variacion_diametro_mm"]
            print(f"Medido en {p['patron_id']}: {medida} mm")
    print(f"Predicción para {args.ajuste} mm de ajuste: {estimacion:.4f} mm")


if __name__ == "__main__":
    main()
