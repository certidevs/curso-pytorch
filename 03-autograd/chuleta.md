# Chuleta: autograd

| Necesitas | Sintaxis |
|---|---|
| Pedir gradiente | `torch.tensor(datos, requires_grad=True)` |
| Calcular gradientes | `perdida.backward()` |
| Leer gradiente | `parametro.grad` |
| Acumular en otro grafo | `parametro.grad = None` antes de derivar |
| Separar del grafo | `tensor.detach()` |
| Desactivar registro | `with torch.no_grad():` o `torch.inference_mode()` |
| Función propia | `torch.autograd.Function` con `forward` y `backward` |
| Comprobar derivada | `torch.autograd.gradcheck()` |

Repite un `forward` nuevo antes de otro `backward()` si el grafo se liberó. Para gradientes por muestra usa `vmap(grad(f))` con los `in_dims` adecuados.
