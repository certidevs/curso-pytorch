"""Descarga y descomprime los datos del taller de PyTorch.

Ejecuta esta orden desde la raíz del repositorio:

    uv run python datos/descargar.py

Los datos no se suben al repositorio. También se copian a las carpetas de
lección y de prácticas para que los programas puedan leerlos con rutas locales.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

URL = "https://files.certidevs.com/downloads/827ce8045860b21c/taller-pytorch.zip"
SHA256 = "827ce8045860b21c02d80d99f61d65a8ba9dd70bec154d675f3359570a29efea"
AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
FICHEROS = ("calibracion.csv", "sensores.csv", "imagenes.csv", "partes.csv")


def bajar(temporal: Path) -> Path:
    destino = temporal / "taller-pytorch.zip"
    with urllib.request.urlopen(URL, timeout=90) as respuesta, destino.open("wb") as salida:
        shutil.copyfileobj(respuesta, salida)
    real = hashlib.sha256(destino.read_bytes()).hexdigest()
    if real != SHA256:
        raise SystemExit(f"La descarga no coincide con el hash esperado: {real}")
    return destino


def descomprimir(zip_path: Path) -> None:
    with ZipFile(zip_path) as archivo:
        for entrada in archivo.infolist():
            ruta = PurePosixPath(entrada.filename)
            if len(ruta.parts) < 3 or ruta.parts[:2] != ("taller-pytorch", "datos"):
                continue
            relativa = Path(*ruta.parts[2:])
            if relativa.is_absolute() or ".." in relativa.parts:
                raise SystemExit(f"Ruta no válida en el ZIP: {entrada.filename}")
            destino = AQUI / relativa
            if entrada.is_dir():
                destino.mkdir(parents=True, exist_ok=True)
                continue
            destino.parent.mkdir(parents=True, exist_ok=True)
            with archivo.open(entrada) as origen, destino.open("wb") as salida:
                shutil.copyfileobj(origen, salida)
    faltan = [nombre for nombre in FICHEROS if not (AQUI / nombre).is_file()]
    if faltan or not (AQUI / "imagenes").is_dir():
        raise SystemExit("El ZIP no contiene todos los datos del taller: " + ", ".join(faltan))


def destinos() -> list[Path]:
    sale: list[Path] = []
    for modulo in sorted(RAIZ.iterdir()):
        if not modulo.is_dir() or not re.match(r"^\d{2}-", modulo.name):
            continue
        for hija in sorted(modulo.iterdir()):
            if hija.is_dir() and re.match(r"^\d{2}-", hija.name):
                sale.append(hija)
        practicas = modulo / "practicas"
        if practicas.is_dir():
            sale.append(practicas)
    return sale


def copiar_a_lecciones() -> int:
    total = 0
    for carpeta in destinos():
        destino = carpeta / "datos"
        if destino.exists():
            shutil.rmtree(destino)
        shutil.copytree(
            AQUI,
            destino,
            ignore=shutil.ignore_patterns("descargar.py", "__pycache__"),
        )
        total += 1
    return total


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="pytorch-datos-") as temporal:
        zip_path = bajar(Path(temporal))
        descomprimir(zip_path)
    total = copiar_a_lecciones()
    print(f"Listo: {len(FICHEROS)} tablas y las imágenes en datos/.")
    print(f"Datos locales creados en {total} carpetas de práctica y lección.")


if __name__ == "__main__":
    main()
