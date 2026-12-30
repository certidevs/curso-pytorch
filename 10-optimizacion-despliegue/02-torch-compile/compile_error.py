import torch
from torch import nn

from entrenar_cnn import crear_cnn

class ConPrint(nn.Module):
    def __init__(self, red):
        super().__init__()
        self.red = red

    def forward(self, x):
        print("forma:", tuple(x.shape))
        return self.red(x)

cnn = crear_cnn()
cnn.load_state_dict(torch.load("modelos/cnn-taller.pt", weights_only=True))
cnn.eval()

roto = torch.compile(ConPrint(cnn), backend="aot_eager", fullgraph=True)
try:
    with torch.inference_mode():
        roto(torch.rand(3, 3, 32, 32))
except Exception as err:
    print("Tipo:", type(err).__name__)
    for linea in str(err).splitlines()[:2]:
        print(linea.strip())
