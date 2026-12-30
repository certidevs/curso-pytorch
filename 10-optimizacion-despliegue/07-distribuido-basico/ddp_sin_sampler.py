import torch.distributed as dist
from torch.utils.data import DataLoader

from ddp_taller import OchoFotos

dist.init_process_group("gloo")
rango = dist.get_rank()
indices, _, _ = next(iter(DataLoader(OchoFotos(), batch_size=8)))
todos = [None] * dist.get_world_size()
dist.all_gather_object(todos, indices.tolist())
if rango == 0:
    for r, lista in enumerate(todos):
        print(f"rango {r} sin sampler: {lista}")
    repetidos = sorted(set(todos[0]) & set(todos[1]))
    if repetidos:
        print(f"ERROR: índices repetidos entre rangos: {repetidos}")
dist.destroy_process_group()
