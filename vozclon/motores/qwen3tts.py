"""Motor TTS: Qwen3-TTS (texto → tu voz hablada), la alternativa open source a ElevenLabs.

Por qué este (dic-2026, ver docs/TTS_QWEN3.md): pesos Apache-2.0, español
nativo, clonación con 3-15 s + transcripción, y fine-tune de un hablante para
calidad tipo "Professional Voice Clone". Corre en su propio venv
(scripts/instalar_qwen3tts.sh); aquí solo armamos el comando.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ..config import Config
from .base import Motor, Peticion

RUNNER = Path(__file__).with_name("qwen3tts_runner.py")


class Qwen3TTS(Motor):
    nombre = "qwen3tts"
    descripcion = "Qwen3-TTS: texto a tu voz hablada (zero-shot o fine-tune), Apache-2.0"

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @property
    def finetune(self) -> bool:
        return bool(self.cfg.tts_hablante)

    def verificar(self) -> list[str]:
        problemas = []
        py = self.cfg.qwen_python
        if "/" in py or "\\" in py:
            if not Path(py).exists():
                problemas.append(f"no existe {py} (corre scripts/instalar_qwen3tts.sh)")
        elif shutil.which(py) is None:
            problemas.append(f"no encuentro '{py}' en el PATH")
        if self.finetune:
            if not Path(self.cfg.tts_modelo).exists():
                problemas.append(f"VOZCLON_TTS_HABLANTE pide un checkpoint local y no existe: {self.cfg.tts_modelo}")
        else:
            ref = self.cfg.referencia_habla
            if ref is None or not ref.exists():
                problemas.append("falta VOZCLON_REFERENCIA_HABLA: un wav de 5-15 s de tu voz hablando, en seco")
            t = self.cfg.referencia_habla_texto
            if t is not None and not t.exists():
                problemas.append(f"VOZCLON_REFERENCIA_HABLA_TEXTO no existe: {t}")
        return problemas

    def avisos(self) -> list[str]:
        if not self.finetune and self.cfg.referencia_habla_texto is None:
            return ["Sin VOZCLON_REFERENCIA_HABLA_TEXTO (transcripción exacta de la referencia) "
                    "se clona solo con el x-vector y se parece menos a ti."]
        return []

    def comando(self, p: Peticion) -> tuple[list[str], Path | None]:
        salida = p.salida_dir / "tts.wav"
        argv = [self.cfg.qwen_python, str(RUNNER),
                "--texto-archivo", str(p.voz_fuente),
                "--salida", str(salida),
                "--modelo", str(self.cfg.tts_modelo),
                "--idioma", str(p.extra.get("idioma", self.cfg.tts_idioma))]
        if self.finetune:
            argv += ["--hablante", self.cfg.tts_hablante]
        else:
            argv += ["--referencia", str(self.cfg.referencia_habla)]
            if self.cfg.referencia_habla_texto:
                argv += ["--referencia-texto", str(self.cfg.referencia_habla_texto)]
        for clave, flag in (("semilla", "--semilla"), ("temperatura", "--temperatura"),
                            ("device", "--device"), ("max_chars", "--max-chars")):
            if clave in p.extra:
                argv += [flag, str(p.extra[clave])]
        return argv, None

    def localizar_salida(self, p: Peticion) -> Path:
        ruta = p.salida_dir / "tts.wav"
        if not ruta.exists():
            raise FileNotFoundError(f"Qwen3-TTS no dejó {ruta}")
        return ruta

    def info(self) -> dict:
        return {**super().info(), "tipo": "tts", "modo": "fine-tune" if self.finetune else "zero-shot",
                "avisos": self.avisos()}
