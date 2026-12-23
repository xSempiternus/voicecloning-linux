"""Utilidades de audio mínimas (numpy + soundfile + scipy), sin librosa."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR_TRABAJO = 44100


def cargar(ruta: str | Path, sr: int | None = SR_TRABAJO, mono: bool = True) -> tuple[np.ndarray, int]:
    """Carga un archivo; devuelve float32 [-1, 1]. Con mono=True promedia canales."""
    datos, sr_orig = sf.read(str(ruta), dtype="float32", always_2d=True)
    if mono:
        datos = datos.mean(axis=1)
    if sr is not None and sr != sr_orig:
        datos = remuestrear(datos, sr_orig, sr)
        sr_orig = sr
    return datos.astype(np.float32), sr_orig


def remuestrear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g, axis=0).astype(np.float32)


def guardar(ruta: str | Path, x: np.ndarray, sr: int) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(ruta), x, sr, subtype="PCM_16")
    return ruta


def rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    return 20 * np.log10(max(rms, 1e-9))


def normalizar_rms(x: np.ndarray, objetivo_db: float = -20.0, techo: float = 0.98) -> np.ndarray:
    """Ganancia lineal a un RMS objetivo, sin recorte. No es una compresión:
    no deforma la onda (a diferencia de clean_audio_pitching.py)."""
    if not x.size:
        return x
    g = 10 ** ((objetivo_db - rms_db(x)) / 20)
    y = x * g
    pico = float(np.max(np.abs(y)))
    if pico > techo:
        y = y * (techo / pico)
    return y.astype(np.float32)


def mezclar(voz: np.ndarray, instrumental: np.ndarray, ganancia_voz_db: float = 0.0,
            ganancia_inst_db: float = 0.0) -> np.ndarray:
    """Suma voz + instrumental (misma frecuencia de muestreo). Rellena con ceros
    al largo mayor en vez de cortar la canción, y evita el clipping escalando."""
    n = max(len(voz), len(instrumental))
    v = np.zeros(n, np.float32)
    i = np.zeros(n, np.float32)
    v[: len(voz)] = voz * 10 ** (ganancia_voz_db / 20)
    i[: len(instrumental)] = instrumental * 10 ** (ganancia_inst_db / 20)
    m = v + i
    pico = float(np.max(np.abs(m))) if n else 0.0
    if pico > 0.98:
        m *= 0.98 / pico
    return m


def trozos_por_silencio(x: np.ndarray, sr: int, umbral_db: float = -40.0, min_s: float = 3.0,
                        max_s: float = 15.0, silencio_min_s: float = 0.3) -> list[tuple[int, int]]:
    """Corta en tramos de voz separados por silencios. Devuelve (inicio, fin) en muestras.
    Tramos largos se parten en trozos <= max_s; tramos cortos (< min_s) se descartan."""
    marco = int(0.02 * sr)
    if marco <= 0 or len(x) < marco:
        return []
    n = len(x) // marco
    energia = np.sqrt(np.mean(x[: n * marco].reshape(n, marco) ** 2, axis=1) + 1e-12)
    ref = np.max(energia)
    activo = 20 * np.log10(energia / (ref + 1e-12) + 1e-12) > umbral_db
    min_sil = max(1, int(silencio_min_s / 0.02))
    tramos: list[tuple[int, int]] = []
    inicio = None
    silencio = 0
    for k, a in enumerate(activo):
        if a:
            if inicio is None:
                inicio = k
            silencio = 0
        elif inicio is not None:
            silencio += 1
            if silencio >= min_sil:
                tramos.append((inicio, k - silencio + 1))
                inicio, silencio = None, 0
    if inicio is not None:
        tramos.append((inicio, n))
    salida = []
    max_m = int(max_s / 0.02)
    for a, b in tramos:
        while b - a > max_m:
            salida.append((a, a + max_m))
            a += max_m
        if (b - a) * 0.02 >= min_s:
            salida.append((a, b))
    return [(a * marco, b * marco) for a, b in salida]
