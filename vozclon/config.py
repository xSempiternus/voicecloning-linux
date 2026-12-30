"""Configuración por variables de entorno (nada de rutas fijas de Windows)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def _ruta(var: str, defecto: Path | None) -> Path | None:
    valor = os.environ.get(var)
    if valor:
        return Path(valor).expanduser().resolve()
    return defecto


@dataclass
class Config:
    # Carpetas de trabajo (ignoradas por git)
    datos: Path = field(default_factory=lambda: _ruta("VOZCLON_DATOS", RAIZ / "data" / "v2"))
    # Motores externos clonados con scripts/instalar_motores.sh
    seedvc_dir: Path | None = field(default_factory=lambda: _ruta("VOZCLON_SEEDVC_DIR", RAIZ / "third_party" / "seed-vc"))
    applio_dir: Path | None = field(default_factory=lambda: _ruta("VOZCLON_APPLIO_DIR", RAIZ / "third_party" / "Applio"))
    # Python de cada motor (cada uno con su propio venv para no mezclar dependencias)
    seedvc_python: str = field(default_factory=lambda: os.environ.get("VOZCLON_SEEDVC_PYTHON", "python"))
    applio_python: str = field(default_factory=lambda: os.environ.get("VOZCLON_APPLIO_PYTHON", "python"))
    # Tu voz
    referencia: Path | None = field(default_factory=lambda: _ruta("VOZCLON_REFERENCIA", None))  # 10-30 s, para Seed-VC
    modelo_pth: Path | None = field(default_factory=lambda: _ruta("VOZCLON_MODELO_PTH", None))  # modelo Applio
    modelo_index: Path | None = field(default_factory=lambda: _ruta("VOZCLON_MODELO_INDEX", None))
    seedvc_checkpoint: Path | None = field(default_factory=lambda: _ruta("VOZCLON_SEEDVC_CHECKPOINT", None))  # fine-tune opcional
    seedvc_config: Path | None = field(default_factory=lambda: _ruta("VOZCLON_SEEDVC_CONFIG", None))
    # TTS (habla) con Qwen3-TTS, en su propio venv (scripts/instalar_qwen3tts.sh)
    qwen_python: str = field(default_factory=lambda: os.environ.get(
        "VOZCLON_QWEN_PYTHON", str(RAIZ / "third_party" / "qwen3-tts" / ".venv" / "bin" / "python")))
    tts_modelo: str = field(default_factory=lambda: os.environ.get("VOZCLON_TTS_MODELO", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"))
    tts_idioma: str = field(default_factory=lambda: os.environ.get("VOZCLON_TTS_IDIOMA", "spanish"))
    tts_hablante: str | None = field(default_factory=lambda: os.environ.get("VOZCLON_TTS_HABLANTE") or None)  # solo con fine-tune
    referencia_habla: Path | None = field(default_factory=lambda: _ruta("VOZCLON_REFERENCIA_HABLA", None))  # 5-15 s hablando
    referencia_habla_texto: Path | None = field(default_factory=lambda: _ruta("VOZCLON_REFERENCIA_HABLA_TEXTO", None))
    # Rango vocal medido de tu voz (Hz); si falta, se calcula desde la referencia
    rango_voz: tuple[float, float] | None = None

    def asegurar_carpetas(self) -> None:
        for sub in ("subidas", "resultados", "trabajos"):
            (self.datos / sub).mkdir(parents=True, exist_ok=True)
