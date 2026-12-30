from __future__ import annotations

from ..config import Config
from .applio import Applio
from .base import Motor, MotorNoDisponible, Peticion
from .qwen3tts import Qwen3TTS
from .seedvc import SeedVC

MOTORES = {"seedvc": SeedVC, "applio": Applio}  # voz → tu voz (canto)
MOTORES_TTS = {"qwen3tts": Qwen3TTS}               # texto → tu voz (habla)


def obtener_motor(nombre: str, cfg: Config) -> Motor:
    try:
        return MOTORES[nombre](cfg)
    except KeyError:
        raise ValueError(f"Motor desconocido: {nombre}. Opciones: {', '.join(MOTORES)}") from None


def obtener_tts(nombre: str, cfg: Config) -> Motor:
    try:
        return MOTORES_TTS[nombre](cfg)
    except KeyError:
        raise ValueError(f"Motor TTS desconocido: {nombre}. Opciones: {', '.join(MOTORES_TTS)}") from None


def todos(cfg: Config) -> list[Motor]:
    return [c(cfg) for c in (*MOTORES.values(), *MOTORES_TTS.values())]


__all__ = ["Motor", "MotorNoDisponible", "Peticion", "SeedVC", "Applio", "Qwen3TTS", "MOTORES",
           "MOTORES_TTS", "obtener_motor", "obtener_tts", "todos"]
