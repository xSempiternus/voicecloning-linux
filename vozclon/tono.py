"""Rango de tono (F0) y transposición sugerida.

El modelo anterior convirtió "Thinking Out Loud" sin transponer: si tu dataset no
cubre las notas de la canción, el modelo recibe un F0 que nunca vio. Este módulo
mide ambos rangos y sugiere cuántos semitonos mover la voz.

Estimador: YIN simplificado (de Cheveigné & Kawahara, 2002) en numpy, suficiente
para medir rangos (percentiles), no para afinar nota a nota.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

F0_MIN = 65.0     # ~C2
F0_MAX = 1100.0   # ~C#6


def f0_yin(x: np.ndarray, sr: int, marco: int = 2048, salto: int = 512, umbral: float = 0.15,
           fmin: float = F0_MIN, fmax: float = F0_MAX) -> np.ndarray:
    """F0 por marco en Hz; 0 donde no hay voz."""
    tau_min = max(2, int(sr / fmax))
    tau_max = min(marco // 2, int(sr / fmin))
    if len(x) < marco:
        return np.zeros(0)
    n = 1 + (len(x) - marco) // salto
    idx = np.arange(marco)[None, :] + salto * np.arange(n)[:, None]
    marcos = x[idx].astype(np.float64)
    marcos -= marcos.mean(axis=1, keepdims=True)
    energia = np.sqrt(np.mean(marcos ** 2, axis=1))
    w = marco // 2
    # función diferencia vía autocorrelación con FFT
    # r(tau) = sum_{j<w} x_j x_{j+tau}: correlación de la ventana con el marco completo
    tam = 1 << int(np.ceil(np.log2(marco + w)))
    F_marco = np.fft.rfft(marcos, tam, axis=1)
    F_ventana = np.fft.rfft(marcos[:, :w], tam, axis=1)
    ac = np.fft.irfft(np.conj(F_ventana) * F_marco, tam, axis=1)[:, : tau_max + 1]
    cuad = np.cumsum(marcos ** 2, axis=1)
    e0 = cuad[:, w - 1][:, None]
    taus = np.arange(tau_max + 1)
    fin = np.minimum(w - 1 + taus, marco - 1)
    ini = taus - 1
    et = cuad[:, fin] - np.where(ini >= 0, cuad[:, np.clip(ini, 0, None)], 0)
    # d(tau) = sum (x_j - x_{j+tau})^2 = e0 + e_tau - 2 r(tau)
    d = e0 + et - 2 * ac
    d[:, 0] = 0
    cmnd = np.ones_like(d)
    acum = np.cumsum(d[:, 1:], axis=1)
    cmnd[:, 1:] = d[:, 1:] * np.arange(1, tau_max + 1)[None, :] / np.maximum(acum, 1e-12)
    f0 = np.zeros(n)
    umbral_energia = 0.02 * np.max(energia) if np.max(energia) > 0 else 0
    for k in range(n):
        if energia[k] <= umbral_energia:
            continue
        fila = cmnd[k, tau_min:]
        bajo = np.nonzero(fila < umbral)[0]
        if bajo.size == 0:
            continue
        t = bajo[0]
        while t + 1 < fila.size and fila[t + 1] < fila[t]:
            t += 1
        tau = t + tau_min
        # interpolación parabólica
        if 1 <= tau < tau_max:
            a, b, c = cmnd[k, tau - 1], cmnd[k, tau], cmnd[k, tau + 1]
            den = a - 2 * b + c
            tau = tau + (0.5 * (a - c) / den if den != 0 else 0.0)
        f0[k] = sr / tau
    return f0


def hz_a_nota(f: float) -> str:
    if f <= 0:
        return "-"
    nombres = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    m = int(round(69 + 12 * np.log2(f / 440.0)))
    return f"{nombres[m % 12]}{m // 12 - 1}"


@dataclass
class Rango:
    p05: float
    mediana: float
    p95: float
    voz_pct: float  # % de marcos con voz

    def a_dict(self) -> dict:
        d = asdict(self)
        d.update({k + "_nota": hz_a_nota(v) for k, v in asdict(self).items() if k != "voz_pct"})
        return d


def rango(f0: np.ndarray) -> Rango | None:
    voz = f0[f0 > 0]
    if voz.size < 5:
        return None
    p05, med, p95 = np.percentile(voz, [5, 50, 95])
    return Rango(float(p05), float(med), float(p95), float(100 * voz.size / max(f0.size, 1)))


@dataclass
class Transposicion:
    semitonos: int          # recomendado
    exacto: float           # desplazamiento que iguala medianas
    por_octava: int         # múltiplo de 12 más cercano (mantiene la tonalidad)
    cobertura_pct: float    # % de notas de la canción dentro de tu rango tras transponer
    motivo: str

    def a_dict(self) -> dict:
        return asdict(self)


def sugerir_transposicion(cancion: Rango, voz: Rango, con_instrumental: bool = True) -> Transposicion:
    """Con instrumental original, solo se recomiendan octavas: mover la voz un
    número de semitonos que no sea múltiplo de 12 la saca de tono respecto al
    instrumental. A capella se recomienda el desplazamiento exacto redondeado."""
    exacto = 12 * float(np.log2(voz.mediana / cancion.mediana))
    octava = int(12 * round(exacto / 12))
    elegido = octava if con_instrumental else int(round(exacto))

    def cobertura(st: int) -> float:
        # fracción del intervalo [p05, p95] de la canción (en semitonos) que cae en el tuyo
        s_lo = 12 * np.log2(cancion.p05) + st
        s_hi = 12 * np.log2(cancion.p95) + st
        v_lo, v_hi = 12 * np.log2(voz.p05), 12 * np.log2(voz.p95)
        inter = max(0.0, min(s_hi, v_hi) - max(s_lo, v_lo))
        return 100 * inter / max(s_hi - s_lo, 1e-6)

    cob = cobertura(elegido)
    if con_instrumental:
        motivo = "Con instrumental: solo octavas para no desafinar respecto a la pista."
        if cob < 70:
            motivo += (f" Ojo: aun así solo {cob:.0f}% de la melodía cae en tu rango; "
                       "conviene grabar más notas en ese registro o elegir otra canción.")
    else:
        motivo = "A capella: desplazamiento exacto para centrar la melodía en tu rango."
    return Transposicion(elegido, round(exacto, 2), octava, round(cob, 1), motivo)
