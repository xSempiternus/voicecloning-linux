"""Prepara tu dataset de HABLA para el fine-tune de Qwen3-TTS (calidad tipo
"Professional Voice Clone" de ElevenLabs).

Entrada: una carpeta con clips de tu voz (1-15 s, en seco, sin música) y, al
lado de cada uno, un .txt con la transcripción exacta (`frase_001.wav` +
`frase_001.txt`). Salida: los clips en mono 24 kHz nivelados, una copia de la
referencia y `train_raw.jsonl` con el formato de Qwen3-TTS/finetuning
({"audio", "text", "ref_audio"}, la misma referencia en todas las filas,
como recomienda su README).
"""

from __future__ import annotations

import json
from pathlib import Path

from . import audio

SR_QWEN = 24000
EXTENSIONES = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
MIN_S, MAX_S = 1.0, 15.0
MIN_RECOMENDADO_MIN = 10.0  # su README habla de 30-100 clips; 10+ min cubre bien tu prosodia


def preparar_tts(entrada: Path, salida: Path, referencia: Path) -> dict:
    salida.mkdir(parents=True, exist_ok=True)
    clips_dir = salida / "clips"
    clips_dir.mkdir(exist_ok=True)
    ref, sr_ref = audio.cargar(referencia, sr=SR_QWEN)
    ref_out = audio.guardar(salida / "referencia.wav", audio.normalizar_rms(ref, -20.0), SR_QWEN)

    filas, sin_texto, descartados, errores = [], [], [], []
    segundos = 0.0
    for f in sorted(p for p in Path(entrada).rglob("*") if p.suffix.lower() in EXTENSIONES):
        txt = f.with_suffix(".txt")
        if not txt.exists():
            sin_texto.append(f.name)
            continue
        texto = " ".join(txt.read_text(encoding="utf-8").split())
        try:
            x, _ = audio.cargar(f, sr=SR_QWEN)
        except Exception as e:  # mp3/m4a pueden requerir ffmpeg
            errores.append(f"{f.name}: {e}")
            continue
        dur = len(x) / SR_QWEN
        if not texto or not (MIN_S <= dur <= MAX_S):
            descartados.append(f"{f.name}: {dur:.1f} s" + ("" if texto else ", transcripción vacía"))
            continue
        destino = audio.guardar(clips_dir / f"{f.stem}.wav", audio.normalizar_rms(x, -20.0), SR_QWEN)
        filas.append({"audio": str(destino.resolve()), "text": texto, "ref_audio": str(ref_out.resolve())})
        segundos += dur

    jsonl = salida / "train_raw.jsonl"
    jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in filas), encoding="utf-8")
    minutos = segundos / 60
    avisos = []
    if minutos < MIN_RECOMENDADO_MIN:
        avisos.append(f"Solo {minutos:.1f} min con transcripción: apunta a 10-30 min de habla variada "
                      "(preguntas, exclamaciones, frases largas y cortas).")
    if sin_texto:
        avisos.append(f"{len(sin_texto)} audios sin .txt al lado: no entran al fine-tune.")
    if not 3.0 <= len(ref) / sr_ref <= 20.0:
        avisos.append("La referencia debería durar entre 5 y 15 s.")
    reporte = {"clips": len(filas), "minutos": round(minutos, 2), "jsonl": str(jsonl),
               "sin_transcripcion": sin_texto, "descartados": descartados, "errores": errores,
               "avisos": avisos}
    (salida / "reporte_dataset_tts.json").write_text(json.dumps(reporte, ensure_ascii=False, indent=2))
    return reporte
