from pathlib import Path

import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime

from entrenar_cnn import PESOS, Fotos, crear_cnn

torch.set_num_threads(1)

modelo = crear_cnn()
modelo.load_state_dict(torch.load(PESOS, map_location="cpu", weights_only=True))
modelo.eval()
val = Fotos("val")
x3 = torch.stack([val[i][0] for i in range(3)])
with torch.inference_mode():
    referencia = modelo(x3)

# Capturar el grafo, prepararlo para ExecuTorch y escribir el fichero
exportado = torch.export.export(modelo, (x3,))
programa = to_edge_transform_and_lower(exportado).to_executorch()
Path("cnn_taller.pte").write_bytes(programa.buffer)
print(f"cnn_taller.pte: {Path('cnn_taller.pte').stat().st_size} bytes\n\n")

cargado = Runtime.get().load_program("cnn_taller.pte")
print("métodos del fichero:", cargado.method_names)
try:
    cargado.load_method("predict")  # un nombre que no existe
except KeyError as error:
    print("KeyError:", error)
print("\n")

salida = cargado.load_method("forward").execute([x3])[0]
torch.testing.assert_close(salida, referencia, rtol=1e-5, atol=1e-5)
diferencia = (salida - referencia).abs().max().item()
print(f"forma: {tuple(salida.shape)} | mayor diferencia: {diferencia:.1e}")
print("PyTorch:   ", [[round(v, 4) for v in fila] for fila in referencia.tolist()])
print("ExecuTorch:", [[round(v, 4) for v in fila] for fila in salida.tolist()])
print(f"clases: PyTorch {referencia.argmax(1).tolist()}"
      f" | ExecuTorch {salida.argmax(1).tolist()}")
