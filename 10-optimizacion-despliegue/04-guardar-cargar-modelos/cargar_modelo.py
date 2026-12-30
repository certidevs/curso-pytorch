import torch

from entrenar_cnn import crear_cnn
from guardar_modelo import cargar, entrenar_epoca

torch.set_num_threads(1)

x_train, y_train = cargar("train")
x_val, _ = cargar("val")

modelo = crear_cnn()
modelo.load_state_dict(torch.load("pesos_cnn.pt", weights_only=True))
modelo.eval()
with torch.inference_mode():
    logits = modelo(x_val[:3])
print("Forma:", tuple(logits.shape))
print("Logits:", [[round(v, 4) for v in f] for f in logits.tolist()])
print("\n")

guardado = torch.load("checkpoint_cnn.pt", weights_only=True)
referencia = torch.load("referencia_epoca10.pt", weights_only=True)
print(f"Época {guardado['epoca']} | pérdida en validación {guardado['perdida_val']:.4f}")

def epoca_10(con_optimizador):
    red = crear_cnn()
    red.load_state_dict(guardado["modelo"])
    optimizador = torch.optim.AdamW(red.parameters(), lr=0.003)
    planificador = torch.optim.lr_scheduler.StepLR(optimizador, step_size=1, gamma=0.5)
    if con_optimizador:
        optimizador.load_state_dict(guardado["optimizador"])
        planificador.load_state_dict(guardado["planificador"])
    print("  tasa de aprendizaje:", optimizador.param_groups[0]["lr"])
    entrenar_epoca(red, optimizador, x_train, y_train)
    return max((v - referencia[k]).abs().max().item() for k, v in red.state_dict().items())

print("Con el checkpoint completo")
print(f"  diferencia con la referencia: {epoca_10(True):.6f}")
print("Solo con los pesos")
print(f"  diferencia con la referencia: {epoca_10(False):.6f}")
