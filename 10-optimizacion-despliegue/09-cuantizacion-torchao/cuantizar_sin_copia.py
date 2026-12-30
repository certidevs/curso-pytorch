import torch
from torchao.quantization import Int8WeightOnlyConfig, quantize_

from entrenar_cnn import PESOS, Fotos, crear_cnn

modelo = crear_cnn()
modelo.load_state_dict(torch.load(PESOS, map_location="cpu", weights_only=True))
modelo.eval()
val = Fotos("val")
x = torch.stack([val[i][0] for i in range(3)])

cuantizado = modelo  # no es una copia, es otro nombre para el mismo modelo
quantize_(cuantizado, Int8WeightOnlyConfig())
with torch.inference_mode():
    diferencia = (cuantizado(x) - modelo(x)).abs().max().item()

print(f"cuantizado is modelo: {cuantizado is modelo}")
print(f"lineal de modelo: {type(modelo[7].weight).__name__}")
print(f"mayor diferencia: {diferencia:.5f}")
