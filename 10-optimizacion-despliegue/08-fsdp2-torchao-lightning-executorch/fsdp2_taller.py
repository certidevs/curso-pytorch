from copy import deepcopy

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from entrenar_cnn import Fotos, crear_cnn


def un_paso(modelo, optimizador, xs, ys):
    salida = modelo(xs)
    nn.functional.cross_entropy(salida, ys).backward()
    optimizador.step()
    return salida


def main():
    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    rango, procesos = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(1701)
    cnn = crear_cnn()
    referencia = deepcopy(cnn)  # copia que nunca se trocea

    malla = init_device_mesh("cpu", (procesos,))
    for capa in (cnn[0], cnn[3], cnn[7]):
        fully_shard(capa, mesh=malla)
    fully_shard(cnn, mesh=malla)
    optimizador = torch.optim.SGD(cnn.parameters(), lr=0.01)

    fotos = Subset(Fotos("train"), range(8))
    reparto = DistributedSampler(fotos, shuffle=False)
    xs, ys = next(iter(DataLoader(fotos, batch_size=8 // procesos, sampler=reparto)))
    salida = un_paso(cnn, optimizador, xs, ys)

    conv, lineal = cnn[0].weight, cnn[7].weight
    informe = (
        f"rango {rango}: fotos {list(reparto)} | salida {tuple(salida.shape)}"
        f" | conv1 local {tuple(conv.to_local().shape)}"
        f" | lineal local {tuple(lineal.to_local().shape)}"
    )
    informes = [None] * procesos
    dist.all_gather_object(informes, informe)

    # La copia entera da el mismo paso con las ocho fotos juntas
    todas = next(iter(DataLoader(fotos, batch_size=8)))
    un_paso(referencia, torch.optim.SGD(referencia.parameters(), lr=0.01), *todas)

    with torch.no_grad():
        # full_tensor() reúne las piezas: deben llamarlo todos los rangos
        completo = {n: p.full_tensor() for n, p in cnn.named_parameters()}
        trozos = {n: p.to_local() for n, p in cnn.named_parameters()}
    diferencia = max(
        (completo[n] - p).abs().max().item() for n, p in referencia.named_parameters()
    )

    if rango == 0:
        print(f"{type(conv).__name__} global: conv1 {tuple(conv.shape)}"
              f" | lineal {tuple(lineal.shape)}")
        print("\n".join(informes) + "\n\n")
        print(f"mayor diferencia con la copia sin trocear: {diferencia:.1e}\n\n")
        suelta = crear_cnn()
        try:
            suelta.load_state_dict(trozos)
        except RuntimeError as error:
            print("ERROR con to_local():")
            print(str(error).splitlines()[1].strip())
        suelta.load_state_dict(completo)
        print("con full_tensor(): pesos cargados en una CNN sin trocear")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
