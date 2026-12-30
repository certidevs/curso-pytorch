import onnxruntime as ort
import torch

from entrenar_cnn import crear_cnn

modelo = crear_cnn()
modelo.load_state_dict(torch.load("modelos/cnn-taller.pt", weights_only=True))
modelo.eval()

torch.onnx.export(
    modelo,
    (torch.rand(3, 3, 32, 32),),
    "cnn_fija.onnx",
    dynamo=True,
    input_names=["piezas"],
    external_data=False,
    verbose=False,
)
sesion = ort.InferenceSession("cnn_fija.onnx", providers=["CPUExecutionProvider"])
try:
    sesion.run(None, {"piezas": torch.rand(1, 3, 32, 32).numpy()})
except Exception as err:
    print("Tipo:", type(err).__name__)
    for linea in str(err).splitlines()[:2]:
        print(linea)
