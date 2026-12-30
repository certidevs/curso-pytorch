import base64
import io

import litserve as ls
import torch
from fastapi import HTTPException
from PIL import Image
from torchvision.transforms import v2

from entrenar_cnn import crear_cnn

CLASES = {0: "correcta", 1: "rayada"}

class InspectorAPI(ls.LitAPI):
    def setup(self, device):
        torch.set_num_threads(1)
        self.transformar = v2.Compose(
            [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
        )
        self.modelo = crear_cnn()
        pesos = torch.load("modelos/cnn-taller.pt", weights_only=True)
        self.modelo.load_state_dict(pesos)
        self.modelo.eval()

    def decode_request(self, request):
        texto = request.get("imagen")
        if not isinstance(texto, str):
            raise HTTPException(status_code=400, detail="Falta la clave 'imagen'")
        try:
            foto = Image.open(io.BytesIO(base64.b64decode(texto, validate=True)))
        except Exception:
            raise HTTPException(status_code=400, detail="Imagen PNG no válida")
        if foto.format != "PNG" or foto.size != (32, 32):
            raise HTTPException(status_code=400, detail="Se espera PNG de 32 x 32")
        return self.transformar(foto.convert("RGB"))

    def batch(self, inputs):
        print(f"[lote] tamano={len(inputs)}", flush=True)
        return torch.stack(inputs)

    def predict(self, x):
        with torch.inference_mode():
            return torch.softmax(self.modelo(x), dim=1)

    def unbatch(self, output):
        return list(output)

    def encode_response(self, probabilidades):
        indice = int(probabilidades.argmax())
        probabilidad = round(float(probabilidades[indice]), 5)
        return {"clase": CLASES[indice], "probabilidad": probabilidad}

if __name__ == "__main__":
    api = InspectorAPI(max_batch_size=2, batch_timeout=0.15)
    servidor = ls.LitServer(api, accelerator="cpu")
    servidor.run(host="127.0.0.1", port=8009, generate_client_file=False)
