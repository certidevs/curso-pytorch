import csv
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
from PIL import Image
from torchvision.transforms import v2

from entrenar_cnn import crear_cnn

torch.set_num_threads(1)

datos = Path("datos")
with (datos / "imagenes.csv").open(encoding="utf-8", newline="") as f:
    val = [fila for fila in csv.DictReader(f) if fila["split"] == "val"]
transformar = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
x3 = torch.stack(
    [transformar(Image.open(datos / r["ruta"]).convert("RGB")) for r in val[:3]]
)

modelo = crear_cnn()
modelo.load_state_dict(torch.load("modelos/cnn-taller.pt", weights_only=True))
modelo.eval()

lote = torch.export.Dim("batch", min=1, max=8)

programa = torch.export.export(modelo, (x3,), dynamic_shapes=({0: lote},))
torch.export.save(programa, "cnn_taller.pt2")
desde_pt2 = torch.export.load("cnn_taller.pt2").module()

torch.onnx.export(
    modelo,
    (x3,),
    "cnn_taller.onnx",
    dynamo=True,
    input_names=["piezas"],
    output_names=["logits"],
    dynamic_shapes=({0: lote},),
    external_data=False,
    verbose=False,
)
modelo_onnx = onnx.load("cnn_taller.onnx")
onnx.checker.check_model(modelo_onnx)
entrada = modelo_onnx.graph.input[0]
forma = [d.dim_param or d.dim_value for d in entrada.type.tensor_type.shape.dim]
print(f"Entrada de ONNX: {entrada.name} {forma}")
print("\n")

sesion = ort.InferenceSession("cnn_taller.onnx", providers=["CPUExecutionProvider"])
print("Lote | Forma  | Diferencia .pt2 | Diferencia ONNX")
for n in (1, 3):
    x = x3[:n]
    with torch.inference_mode():
        referencia = modelo(x)
        salida_pt2 = desde_pt2(x)
    salida_onnx = torch.from_numpy(sesion.run(None, {"piezas": x.numpy()})[0])
    torch.testing.assert_close(salida_pt2, referencia)
    torch.testing.assert_close(salida_onnx, referencia, rtol=1e-5, atol=1e-5)
    d_pt2 = (salida_pt2 - referencia).abs().max().item()
    d_onnx = (salida_onnx - referencia).abs().max().item()
    print(f"{n:4d} | {tuple(salida_onnx.shape)} | {d_pt2:15.1e} | {d_onnx:.1e}")
