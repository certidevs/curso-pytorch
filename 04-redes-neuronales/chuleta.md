# Chuleta: nn.Module

| Necesitas | Sintaxis |
|---|---|
| Crear un modelo | hereda de `nn.Module` y llama a `super().__init__()` |
| Definir el cálculo | `def forward(self, entradas):` |
| Capa lineal | `nn.Linear(entradas, salidas)` |
| Secuencia de capas | `nn.Sequential(capa1, capa2, ...)` |
| Lista registrada | `nn.ModuleList([...])` |
| Parámetros | `named_parameters()` o `parameters()` |
| Buffer persistente | `self.register_buffer("nombre", tensor)` |
| Hook | `modulo.register_forward_hook(hook)` y `handle.remove()` |

Llama a `modelo(entradas)`, no a `forward()` a mano, para ejecutar los hooks. Usa `train()` para entrenar y `eval()` para evaluar.
