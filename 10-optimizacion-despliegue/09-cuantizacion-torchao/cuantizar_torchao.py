import copy
from pathlib import Path

import torch
from torch.utils.benchmark import Timer
from torchao.quantization import Int8WeightOnlyConfig, quantize_

from entrenar_cnn import PESOS, Fotos, crear_cnn

torch.set_num_threads(1)

fp32 = crear_cnn()
fp32.load_state_dict(torch.load(PESOS, map_location="cpu", weights_only=True))
fp32.eval()

int8 = copy.deepcopy(fp32)  # quantize_ cambia el modelo que recibe
quantize_(int8, Int8WeightOnlyConfig())
for nombre, modelo in (("FP32", fp32), ("int8", int8)):
    print(f"{nombre}: conv1 {type(modelo[0].weight).__name__}"
          f" | lineal {type(modelo[7].weight).__name__}")
print("\n")

torch.save(fp32.state_dict(), "modelos/cnn-fp32.pt")
torch.save(int8.state_dict(), "modelos/cnn-int8.pt")
antes = Path("modelos/cnn-fp32.pt").stat().st_size
despues = Path("modelos/cnn-int8.pt").stat().st_size
print(f"bytes: FP32 {antes} | int8 {despues} | {1 - despues / antes:.1%} menos\n\n")

val = Fotos("val")
x = torch.stack([val[i][0] for i in range(3)])
with torch.inference_mode():
    logits_fp32, logits_int8 = fp32(x), int8(x)
diferencia = (logits_int8 - logits_fp32).abs().max().item()
print(f"mayor diferencia en las puntuaciones: {diferencia:.5f}")
print(f"clases: FP32 {logits_fp32.argmax(1).tolist()}"
      f" | int8 {logits_int8.argmax(1).tolist()}")


def tiempo_ms(modelo):
    with torch.inference_mode():
        medida = Timer("modelo(x)", globals={"modelo": modelo, "x": x})
        return min(medida.blocked_autorange(min_run_time=0.2).times) * 1000


# Cinco rondas alternas: el mejor tiempo es el que menos sufre la carga del equipo
rondas = [(tiempo_ms(fp32), tiempo_ms(int8)) for _ in range(5)]
mejor_fp32, mejor_int8 = (min(columna) for columna in zip(*rondas))
print(f"tiempo por lote: FP32 {mejor_fp32:.3f} ms | int8 {mejor_int8:.3f} ms")
