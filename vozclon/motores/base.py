"""Interfaz común de motores de conversión de voz.

Cada motor externo (Seed-VC, Applio) vive en su propio repo y venv; aquí solo
armamos el comando y lo ejecutamos. Así el backend no hereda sus dependencias
(el error clásico del proyecto anterior: un solo entorno para todo).
"""

from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


class MotorNoDisponible(RuntimeError):
    """El motor no está instalado o falta un archivo necesario (modelo, referencia)."""


@dataclass
class Peticion:
    voz_fuente: Path            # voz aislada de la canción (o tu propia grabación)
    salida_dir: Path            # carpeta donde el motor deja el resultado
    semitonos: int = 0
    extra: dict = field(default_factory=dict)


class Motor(ABC):
    nombre: str = "base"
    descripcion: str = ""

    @abstractmethod
    def verificar(self) -> list[str]:
        """Lista de problemas que impiden usar el motor ([] = listo)."""

    @abstractmethod
    def comando(self, p: Peticion) -> tuple[list[str], Path | None]:
        """(argv, cwd) del proceso que hace la conversión."""

    @abstractmethod
    def localizar_salida(self, p: Peticion) -> Path:
        """Ruta del archivo generado tras ejecutar el comando."""

    def convertir(self, p: Peticion, timeout: int | None = 3600) -> Path:
        problemas = self.verificar()
        if problemas:
            raise MotorNoDisponible(f"{self.nombre}: " + "; ".join(problemas))
        p.salida_dir.mkdir(parents=True, exist_ok=True)
        argv, cwd = self.comando(p)
        r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            cola = (r.stderr or r.stdout or "")[-2000:]
            raise RuntimeError(f"{self.nombre} falló (código {r.returncode}):\n{cola}")
        return self.localizar_salida(p)

    def info(self) -> dict:
        problemas = self.verificar()
        return {"nombre": self.nombre, "descripcion": self.descripcion,
                "listo": not problemas, "problemas": problemas}


def archivo_mas_reciente(carpeta: Path, patrones: tuple[str, ...] = ("*.wav", "*.flac", "*.mp3")) -> Path:
    archivos = [f for pat in patrones for f in carpeta.rglob(pat)]
    if not archivos:
        raise FileNotFoundError(f"No hay audio generado en {carpeta}")
    return max(archivos, key=lambda f: f.stat().st_mtime)
