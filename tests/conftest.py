import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vozclon import audio  # noqa: E402
from vozclon.motores.base import Motor  # noqa: E402

SR = 44100


def seno(f, seg=2.0, sr=SR, amp=0.4):
    t = np.arange(int(seg * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t) + 0.15 * amp * np.sin(4 * np.pi * f * t)).astype(np.float32)


def glissando(f0, f1, seg=3.0, sr=SR, amp=0.4):
    t = np.arange(int(seg * sr)) / sr
    f = f0 * (f1 / f0) ** (t / seg)
    fase = 2 * np.pi * np.cumsum(f) / sr
    return (amp * np.sin(fase)).astype(np.float32)


class MotorFalso(Motor):
    """Simula un motor: escribe un seno 'convertido' y registra la petición."""
    nombre = "falso"

    def __init__(self, cfg=None):
        self.peticiones = []

    def verificar(self):
        return []

    def comando(self, p):
        return ["true"], None

    def localizar_salida(self, p):
        return p.salida_dir / "out.wav"

    def convertir(self, p, timeout=None):
        self.peticiones.append(p)
        p.salida_dir.mkdir(parents=True, exist_ok=True)
        x, sr = audio.cargar(p.voz_fuente)
        return audio.guardar(p.salida_dir / "out.wav", seno(200, len(x) / sr, sr, 0.05), sr)


@pytest.fixture
def motor_falso():
    return MotorFalso()
