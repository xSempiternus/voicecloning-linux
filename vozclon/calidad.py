"""Métrica de calidad simple para comparar motores (v1 So-VITS, Seed-VC, Applio, Qwen3-TTS).

Tres cosas medibles, en vez de "suena bien / suena mal":

1. **Pitidos** (numpy/scipy, siempre disponible):
   - *tono puro*: tramos donde casi toda la energía está en un solo pico del
     espectro. Es el síntoma de la v1: el vocoder NSF sin aprender deja pasar la
     senoidal de excitación y la voz queda "de fondo". Una voz real reparte la
     energía entre armónicos y formantes.
   - *zumbido constante*: una frecuencia fija muy por encima de su entorno
     durante buena parte del audio (pitido agudo, zumbido de red).
2. **Recorte** (clipping): % de muestras pegadas al techo.
3. **Similitud de hablante** con tu referencia: coseno entre embeddings de
   Resemblyzer (opcional: `pip install resemblyzer`). Sin él se informa
   "no disponible"; no hay sustituto inventado.

Los umbrales son heurísticos y se calibraron con señales sintéticas (ver
tests/test_calidad.py). Sirven para comparar motores entre sí sobre el mismo
texto o canción; la escucha a ciegas sigue siendo el juez final.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import stft

from . import audio

SR_ANALISIS = 16000
# Tono puro: fracción de la energía (50 Hz - 7.5 kHz) en ±2 bins del pico.
UMBRAL_PUREZA = 0.80
MIN_TONO_S = 0.12
# Zumbido: bin fijo >= 20 dB sobre la mediana de su vecindad en >= 80 % de los tramos con sonido.
UMBRAL_ZUMBIDO_DB = 20.0
FRACCION_ZUMBIDO = 0.8

Embebedor = Callable[[np.ndarray, int], np.ndarray]


@dataclass
class Calidad:
    archivo: str
    duracion_s: float
    pitido_tono_puro_s: float
    pitido_tono_puro_pct: float
    zumbidos_hz: list[float]
    recorte_pct: float
    similitud: float | None
    similitud_nota: str
    veredicto: str
    avisos: list[str] = field(default_factory=list)

    def a_dict(self) -> dict:
        return asdict(self)


def _espectro(x: np.ndarray, sr: int, marco_s: float = 0.032, salto_s: float = 0.01):
    nper = int(marco_s * sr)
    _, _, z = stft(x, fs=sr, nperseg=nper, noverlap=nper - int(salto_s * sr), boundary=None, padded=False)
    p = np.abs(z) ** 2  # (bins, tramos)
    freqs = np.fft.rfftfreq(nper, 1 / sr)
    return freqs, p, salto_s


def _tramos_con_sonido(p: np.ndarray, umbral_db: float = -40.0) -> np.ndarray:
    e = p.sum(axis=0) + 1e-20
    return 10 * np.log10(e / e.max()) > umbral_db


def tono_puro(x: np.ndarray, sr: int) -> tuple[float, float]:
    """Segundos y % (sobre tramos con sonido) dominados por una sola senoidal."""
    freqs, p, salto = _espectro(x, sr)
    if p.shape[1] == 0:
        return 0.0, 0.0
    banda = (freqs >= 50) & (freqs <= 7500)
    pb = p[banda]
    activo = _tramos_con_sonido(p)
    total = pb.sum(axis=0) + 1e-20
    k = pb.argmax(axis=0)
    idx = np.clip(k[None, :] + np.arange(-2, 3)[:, None], 0, pb.shape[0] - 1)
    pico = np.take_along_axis(pb, idx, axis=0).sum(axis=0)
    puro = (pico / total > UMBRAL_PUREZA) & activo
    # solo cuentan rachas >= MIN_TONO_S (un tramo suelto no es un pitido)
    min_n = max(1, int(round(MIN_TONO_S / salto)))
    n_puro, racha = 0, 0
    for v in np.append(puro, False):
        if v:
            racha += 1
        else:
            if racha >= min_n:
                n_puro += racha
            racha = 0
    n_activo = int(activo.sum())
    return n_puro * salto, (100.0 * n_puro / n_activo) if n_activo else 0.0


def zumbidos(x: np.ndarray, sr: int, vecindad_hz: float = 250.0) -> list[float]:
    """Frecuencias fijas que sobresalen >= 20 dB de su vecindad en >= 80 % del audio con sonido."""
    freqs, p, _ = _espectro(x, sr, marco_s=0.128)
    activo = _tramos_con_sonido(p)
    if activo.sum() < 5:
        return []
    db = 10 * np.log10(p[:, activo] + 1e-20)
    df = freqs[1] - freqs[0]
    w = max(3, int(vecindad_hz / df)) | 1
    from scipy.ndimage import median_filter

    fondo = median_filter(db, size=(w, 1), mode="nearest")
    exceso = db - fondo
    audible = db > db.max(axis=0, keepdims=True) - 60  # ignora el piso numérico
    sobresale = (exceso > UMBRAL_ZUMBIDO_DB) & audible
    frac = sobresale.mean(axis=1)
    fuerza = np.where(audible, exceso, 0).mean(axis=1)
    ok = (frac >= FRACCION_ZUMBIDO) & (freqs >= 40) & (freqs <= sr / 2 - 200)
    # agrupa bins contiguos y reporta el más persistente de cada grupo
    salida: list[float] = []
    b = 0
    while b < len(ok):
        if not ok[b]:
            b += 1
            continue
        fin = b
        while fin + 1 < len(ok) and ok[fin + 1]:
            fin += 1
        mejor = b + int(np.argmax(fuerza[b:fin + 1]))
        salida.append(round(float(freqs[mejor]), 1))
        b = fin + 1
    return salida


def recorte(x: np.ndarray, techo: float = 0.999) -> float:
    return 100.0 * float(np.mean(np.abs(x) >= techo)) if x.size else 0.0


@contextmanager
def _torch_load_completo(confiables: set[Path]):
    """Mientras dura, `torch.load` de los archivos en `confiables` usa weights_only=False.

    PyTorch >= 2.6 carga con weights_only=True por defecto y el pretrained.pt de
    Resemblyzer (formato anterior a PyTorch 1.6) ya no abre (issue #3). Solo se
    relaja para ese archivo, que viene dentro del paquete instalado; cualquier
    otro torch.load sigue igual. Se restaura al salir.
    """
    import torch  # type: ignore

    original = torch.load

    def cargar(f, *args, **kw):
        if isinstance(f, (str, Path)) and Path(f).resolve() in confiables:
            kw.setdefault("weights_only", False)
        return original(f, *args, **kw)

    torch.load = cargar
    try:
        yield
    finally:
        torch.load = original


def embebedor_resemblyzer() -> Embebedor | None:
    """Devuelve una función audio→embedding si Resemblyzer está instalado."""
    try:
        import resemblyzer  # type: ignore
        from resemblyzer import VoiceEncoder, preprocess_wav  # type: ignore
    except Exception:
        return None
    pesos = (Path(resemblyzer.__file__).resolve().parent / "pretrained.pt").resolve()
    with _torch_load_completo({pesos}):
        enc = VoiceEncoder(verbose=False)

    def emb(x: np.ndarray, sr: int) -> np.ndarray:
        return enc.embed_utterance(preprocess_wav(x, source_sr=sr))

    return emb


def coseno(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def evaluar(ruta: Path, referencia: Path | None = None, embebedor: Embebedor | None = None) -> Calidad:
    x, sr = audio.cargar(ruta, sr=SR_ANALISIS)
    x_orig, _ = audio.cargar(ruta, sr=None)
    dur = len(x) / sr
    seg_puro, pct_puro = tono_puro(x, sr)
    zum = zumbidos(x, sr)
    rec = recorte(x_orig)

    sim, nota = None, "sin referencia"
    if referencia is not None:
        if embebedor is None:
            nota = "no disponible: pip install resemblyzer"
        else:
            r, _ = audio.cargar(referencia, sr=SR_ANALISIS)
            sim = round(coseno(embebedor(x, sr), embebedor(r, sr)), 3)
            nota = "Resemblyzer (coseno; misma persona suele dar > 0.75)"

    avisos = []
    if pct_puro >= 5:
        avisos.append(f"{pct_puro:.0f}% del audio es un tono casi puro: pitido tipo vocoder sin aprender.")
    if zum:
        avisos.append("Zumbido constante en " + ", ".join(f"{f:.0f} Hz" for f in zum[:5]) + ".")
    if rec >= 0.1:
        avisos.append(f"{rec:.2f}% de muestras recortadas (clipping).")
    if sim is not None and sim < 0.75:
        avisos.append(f"Similitud con tu voz baja ({sim}).")
    veredicto = "con problemas" if avisos else "limpio"
    return Calidad(str(ruta), round(dur, 2), round(seg_puro, 2), round(pct_puro, 1), zum,
                   round(rec, 3), sim, nota, veredicto, avisos)


def comparar(rutas: list[Path], referencia: Path | None = None,
             embebedor: Embebedor | None = None) -> list[dict]:
    """Evalúa varios audios y los ordena: primero sin problemas, luego por similitud."""
    res = [evaluar(r, referencia, embebedor).a_dict() for r in rutas]
    res.sort(key=lambda c: (len(c["avisos"]), -(c["similitud"] or 0.0), c["pitido_tono_puro_pct"]))
    return res
