"""Comprueba la sintaxis, las prácticas y, opcionalmente, los cuadernos.

Desde la raíz:

    uv run python comprobar.py
    uv run python comprobar.py --cuadernos

La opción --cuadernos ejecuta también los ejemplos, incluida la preparación de
los pesos de las lecciones de visión. No hace llamadas a APIs de pago.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def archivos(patron: str) -> list[Path]:
    return sorted(
        p for p in RAIZ.rglob(patron)
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    )


def compilar() -> list[str]:
    errores: list[str] = []
    for fichero in archivos("*.py"):
        try:
            ast.parse(fichero.read_text(encoding="utf-8"), filename=str(fichero))
        except SyntaxError as error:
            errores.append(f"{fichero.relative_to(RAIZ)}: {error}")
    for cuaderno in archivos("*.ipynb"):
        datos = json.loads(cuaderno.read_text(encoding="utf-8"))
        for numero, celda in enumerate(datos["cells"], 1):
            if celda["cell_type"] != "code":
                continue
            fuente = celda["source"]
            if isinstance(fuente, list):
                fuente = "".join(fuente)
            try:
                compile(fuente, f"{cuaderno.relative_to(RAIZ)} celda {numero}", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True)
            except SyntaxError as error:
                errores.append(f"{cuaderno.relative_to(RAIZ)} celda {numero}: {error}")
    return errores


def ejecutar(fichero: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(fichero)],
        cwd=fichero.parent,
        capture_output=True,
        text=True,
    )


def practicas() -> list[str]:
    errores: list[str] = []
    plantillas = sorted(RAIZ.glob("*/*/practicas/practica_*.py"))
    soluciones = sorted(RAIZ.glob("*/*/practicas/soluciones/practica_*_resuelta.py"))
    for plantilla in plantillas:
        resultado = ejecutar(plantilla)
        salida = resultado.stdout + resultado.stderr
        if resultado.returncode == 0 or "Práctica sin resolver" not in salida:
            errores.append(f"La plantilla {plantilla.relative_to(RAIZ)} no falla con un mensaje claro.\n{salida[-1200:]}")
    for solucion in soluciones:
        resultado = ejecutar(solucion)
        if resultado.returncode:
            errores.append(f"La solución {solucion.relative_to(RAIZ)} falla.\n{(resultado.stdout + resultado.stderr)[-1800:]}")
    return errores


def cuadernos() -> list[str]:
    errores: list[str] = []
    for cuaderno in archivos("*.ipynb"):
        carpeta = cuaderno.parent
        if (carpeta / "entrenar_cnn.py").exists() and "modelos/cnn-taller.pt" in cuaderno.read_text(encoding="utf-8"):
            if not (carpeta / "modelos/cnn-taller.pt").exists():
                preparacion = ejecutar(carpeta / "entrenar_cnn.py")
                if preparacion.returncode:
                    errores.append(f"No se prepararon los pesos para {cuaderno.relative_to(RAIZ)}.\n{(preparacion.stdout + preparacion.stderr)[-1800:]}")
                    continue
        resultado = subprocess.run(
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--ExecutePreprocessor.timeout=300",
                "--stdout",
                cuaderno.name,
            ],
            cwd=carpeta,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if resultado.returncode:
            errores.append(f"El cuaderno {cuaderno.relative_to(RAIZ)} falla.\n{resultado.stderr[-2400:]}")
        else:
            print(f"Cuaderno correcto: {cuaderno.relative_to(RAIZ)}")
    return errores


def main() -> int:
    errores = compilar()
    if errores:
        print("Errores de sintaxis:", file=sys.stderr)
        print("\n".join(errores), file=sys.stderr)
        return 1
    print("Sintaxis correcta en scripts y cuadernos.")
    errores += practicas()
    if "--cuadernos" in sys.argv[1:]:
        errores += cuadernos()
    if errores:
        print("\n\n".join(errores), file=sys.stderr)
        return 1
    print("Prácticas: las soluciones pasan y las plantillas fallan con mensajes claros.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
