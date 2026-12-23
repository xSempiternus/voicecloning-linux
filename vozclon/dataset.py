"""Prepara tu dataset de voz para Applio/RVC o para el fine-tune de Seed-VC.

- Convierte a mono 44.1 kHz y normaliza volumen con ganancia lineal (sin
  compresión ni filtros que deformen la voz, a diferencia del flujo anterior).
- Corta por silencios en clips de 3-15 s.
- Reporta minutos útiles y tu rango de notas, que es lo que decide si el
  modelo podrá cantar una canción sin pitidos.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import audio, tono

EXTENSIONES = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
MIN_RECOMENDADO_MIN = 10.0


def preparar(entrada: Path, salida: Path, umbral_db: float = -40.0) -> dict:
    archivos = sorted(f for f in Path(entrada).rglob("*") if f.suffix.lower() in EXTENSIONES)
    salida.mkdir(parents=True, exist_ok=True)
    clips, segundos, f0s, errores = 0, 0.0, [], []
    for f in archivos:
        try:
            x, sr = audio.cargar(f)
        except Exception as e:  # mp3/m4a pueden requerir ffmpeg: se reporta, no se cae
            errores.append(f"{f.name}: {e}")
            continue
        for k, (a, b) in enumerate(audio.trozos_por_silencio(x, sr, umbral_db)):
            clip = audio.normalizar_rms(x[a:b], -20.0)
            audio.guardar(salida / f"{f.stem}_{k:03d}.wav", clip, sr)
            clips += 1
            segundos += (b - a) / sr
            y = audio.remuestrear(clip, sr, 16000)
            f0s.append(tono.f0_yin(y, 16000, marco=1024, salto=256))
    r = tono.rango(np.concatenate(f0s)) if f0s else None
    minutos = segundos / 60
    avisos = []
    if minutos < MIN_RECOMENDADO_MIN:
        avisos.append(f"Solo {minutos:.1f} min útiles: para Applio apunta a 15-45 min "
                      "(Seed-VC zero-shot funciona igual con 10-30 s).")
    if r and 12 * np.log2(r.p95 / r.p05) < 12:
        avisos.append("Tu rango grabado cubre menos de una octava: graba escalas y "
                      "frases cantadas graves y agudas, no solo habla.")
    reporte = {"archivos": len(archivos), "clips": clips, "minutos": round(minutos, 2),
               "rango": r.a_dict() if r else None, "avisos": avisos, "errores": errores}
    (salida / "reporte_dataset.json").write_text(json.dumps(reporte, ensure_ascii=False, indent=2))
    return reporte
