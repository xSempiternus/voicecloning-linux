"""Sintetiza texto con tu voz usando Qwen3-TTS. Corre en el venv de Qwen3-TTS.

No importa nada de `vozclon` (se ejecuta por ruta con el python de
third_party/qwen3-tts/.venv), así el backend no hereda torch/transformers.

Dos modos:
- zero-shot (Base): --referencia tu_voz.wav [--referencia-texto transcripcion.txt]
  Con transcripción usa el modo ICL (mejor timbre y prosodia); sin ella, solo el
  embedding de hablante (x-vector), que pierde parecido.
- fine-tune: --modelo output/checkpoint-epoch-N --hablante niko
  (checkpoint propio entrenado con finetuning/sft_12hz.py de Qwen3-TTS).

API verificada contra qwen-tts 0.1.1 (Qwen3TTSModel.generate_voice_clone /
create_voice_clone_prompt / generate_custom_voice).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_FIN_FRASE = re.compile(r"(?<=[.!?…;:])\s+|\n{2,}")


def dividir_texto(texto: str, max_chars: int = 250) -> list[str]:
    """Parte el texto en trozos por frase, sin superar max_chars si se puede.

    Los modelos autoregresivos degradan (repiten, se aceleran, cambian de voz)
    con textos muy largos; trozos de una o dos frases suenan más estables.
    """
    texto = re.sub(r"[ \t]+", " ", texto.strip())
    if not texto:
        return []
    frases = [f.strip() for f in _FIN_FRASE.split(texto) if f.strip()]
    trozos: list[str] = []
    actual = ""
    for f in frases:
        while len(f) > max_chars:  # frase larguísima: corta en coma o espacio
            corte = max(f.rfind(", ", 0, max_chars), f.rfind(" ", 0, max_chars))
            corte = corte if corte > max_chars // 3 else max_chars
            if actual:
                trozos.append(actual)
                actual = ""
            trozos.append(f[:corte + 1].strip())
            f = f[corte + 1:].strip()
        if actual and len(actual) + 1 + len(f) > max_chars:
            trozos.append(actual)
            actual = f
        else:
            actual = f"{actual} {f}".strip()
    if actual:
        trozos.append(actual)
    return trozos


def _leer(ruta: str | None) -> str | None:
    if not ruta:
        return None
    return Path(ruta).read_text(encoding="utf-8").strip() or None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen3-TTS: texto → tu voz")
    ap.add_argument("--texto-archivo", required=True, action="append",
                    help="txt a sintetizar; repítelo para varias frases con una sola carga del modelo")
    ap.add_argument("--salida", required=True, action="append",
                    help="wav de salida, uno por --texto-archivo y en el mismo orden")
    ap.add_argument("--modelo", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--idioma", default="spanish")
    ap.add_argument("--referencia", help="wav de tu voz, 5-15 s, en seco")
    ap.add_argument("--referencia-texto", help="txt con la transcripción exacta de la referencia")
    ap.add_argument("--hablante", help="nombre del hablante del fine-tune (activa generate_custom_voice)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    ap.add_argument("--max-chars", type=int, default=250)
    ap.add_argument("--pausa", type=float, default=0.25, help="silencio entre trozos (s)")
    ap.add_argument("--semilla", type=int, default=1234)
    ap.add_argument("--temperatura", type=float, default=None)
    a = ap.parse_args(argv)

    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    device = a.device if a.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu")
    if a.dtype == "auto":
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    else:
        dtype = getattr(torch, a.dtype)
    kw = {"device_map": device, "dtype": dtype}
    try:
        import flash_attn  # noqa: F401
        if dtype in (torch.bfloat16, torch.float16):
            kw["attn_implementation"] = "flash_attention_2"
    except ImportError:
        pass
    if device == "cpu":
        print("Aviso: sin GPU CUDA, va a ser lento.", file=sys.stderr)

    if len(a.texto_archivo) != len(a.salida):
        print("Pasa un --salida por cada --texto-archivo.", file=sys.stderr)
        return 2
    trabajos = [(dividir_texto(_leer(t) or "", a.max_chars), Path(o)) for t, o in zip(a.texto_archivo, a.salida)]
    vacios = [t for t, (trozos, _) in zip(a.texto_archivo, trabajos) if not trozos]
    if vacios:
        print("El texto está vacío: " + ", ".join(vacios), file=sys.stderr)
        return 2

    torch.manual_seed(a.semilla)
    modelo = Qwen3TTSModel.from_pretrained(a.modelo, **kw)
    gen = {} if a.temperatura is None else {"temperature": a.temperatura}

    if a.hablante:
        def sintetizar(t):
            return modelo.generate_custom_voice(text=t, speaker=a.hablante, language=a.idioma, **gen)
    else:
        if not a.referencia:
            print("Falta --referencia (o --hablante con un checkpoint de fine-tune).", file=sys.stderr)
            return 2
        ref_texto = _leer(a.referencia_texto)
        prompt = modelo.create_voice_clone_prompt(
            ref_audio=a.referencia, ref_text=ref_texto, x_vector_only_mode=ref_texto is None)
        if ref_texto is None:
            print("Aviso: sin transcripción de la referencia se usa solo el x-vector (menos parecido).",
                  file=sys.stderr)

        def sintetizar(t):
            return modelo.generate_voice_clone(text=t, language=a.idioma, voice_clone_prompt=prompt, **gen)

    # El modelo y el prompt de tu voz se cargan una vez para todas las frases (issue #3).
    for n, (trozos, salida_wav) in enumerate(trabajos, 1):
        partes, sr = [], None
        for i, t in enumerate(trozos, 1):
            wavs, sr = sintetizar(t)
            partes.append(np.asarray(wavs[0], dtype=np.float32).reshape(-1))
            print(f"[{n}/{len(trabajos)}] trozo {i}/{len(trozos)}: {len(t)} caracteres", file=sys.stderr)
        silencio = np.zeros(int(a.pausa * sr), np.float32)
        salida = np.concatenate([p for x in partes for p in (x, silencio)][:-1])
        salida_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(salida_wav, salida, sr, subtype="PCM_16")
        print(salida_wav)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
