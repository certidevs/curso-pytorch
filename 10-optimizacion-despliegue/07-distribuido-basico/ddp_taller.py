import csv
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms import v2

from entrenar_cnn import crear_cnn

torch.set_num_threads(1)

class OchoFotos(Dataset):
    def __init__(self):
        self.datos = Path("datos")
        with (self.datos / "imagenes.csv").open(encoding="utf-8", newline="") as f:
            self.filas = [r for r in csv.DictReader(f) if r["split"] == "train"][:8]
        self.t = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

    def __len__(self):
        return len(self.filas)

    def __getitem__(self, i):
        fila = self.filas[i]
        foto = Image.open(self.datos / fila["ruta"]).convert("RGB")
        return i, self.t(foto), int(fila["clase"] == "rayada")

def main():
    dist.init_process_group("gloo")
    rango, total = dist.get_rank(), dist.get_world_size()

    fotos = OchoFotos()
    reparto = DistributedSampler(fotos, num_replicas=total, rank=rango, shuffle=False)
    indices, xs, ys = next(iter(DataLoader(fotos, batch_size=4, sampler=reparto)))
    todos = [None] * total
    dist.all_gather_object(todos, indices.tolist())
    if rango == 0:
        for r, lista in enumerate(todos):
            print(f"rango {r}: índices {lista}")
        print("\n")

    torch.manual_seed(1701)
    cnn = crear_cnn()
    ddp = DDP(cnn)
    optimizador = torch.optim.SGD(ddp.parameters(), lr=0.01)
    perdida = nn.functional.cross_entropy(ddp(xs), ys)
    perdida.backward()

    gradiente = cnn[0].weight.grad
    del_rango_0 = gradiente.clone()
    dist.broadcast(del_rango_0, src=0)
    iguales = torch.equal(gradiente, del_rango_0)
    optimizador.step()

    linea = (
        f"rango {rango}: pérdida {perdida.item():.4f} | "
        f"norma del gradiente {gradiente.norm().item():.4f} | igual al del rango 0: {iguales}"
    )
    dist.all_gather_object(todos, linea)
    if rango == 0:
        print("\n".join(todos))
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
