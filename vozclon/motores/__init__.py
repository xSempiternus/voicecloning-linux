from __future__ import annotations

from ..config import Config
from .applio import Applio
from .base import Motor, MotorNoDisponible, Peticion
from .seedvc import SeedVC

MOTORES = {"seedvc": SeedVC, "applio": Applio}


def obtener_motor(nombre: str, cfg: Config) -> Motor:
    try:
        return MOTORES[nombre](cfg)
    except KeyError:
        raise ValueError(f"Motor desconocido: {nombre}. Opciones: {', '.join(MOTORES)}") from None


__all__ = ["Motor", "MotorNoDisponible", "Peticion", "SeedVC", "Applio", "MOTORES", "obtener_motor"]
