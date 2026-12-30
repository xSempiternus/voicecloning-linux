"""vozclon: pipeline v2 de clonación de voz (canto y habla).

Reemplaza el flujo So-VITS-SVC del repo por motores modernos e intercambiables:
- Seed-VC (zero-shot, sin entrenar) para probar el mismo día.
- Applio / RVC v2 (entrenado con tu voz) para máxima calidad.
- Qwen3-TTS para que diga cualquier texto con tu voz (habla).

Ver docs/PROPUESTA_V2.md y docs/TTS_QWEN3.md.
"""

__version__ = "0.1.0"
