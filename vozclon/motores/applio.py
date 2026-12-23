"""Motor B: Applio (RVC v2) con un modelo entrenado con TU voz. Máxima calidad.

Flags de `python core.py infer` según github.com/IAHispano/Applio (core.py):
--input-path --output-path --pth-path --index-path --pitch --f0-method
--index-rate --protect --export-format. El entrenamiento se hace en la UI de
Applio o con sus subcomandos preprocess/extract/train/index (ver docs/PROPUESTA_V2.md).
"""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from .base import Motor, Peticion


class Applio(Motor):
    nombre = "applio"
    descripcion = "Applio / RVC v2 entrenado con tu voz (RMVPE)"

    def __init__(self, cfg: Config, f0_metodo: str = "rmvpe", index_rate: float = 0.5,
                 protect: float = 0.33):
        self.cfg = cfg
        self.f0_metodo = f0_metodo
        self.index_rate = index_rate
        self.protect = protect

    def verificar(self) -> list[str]:
        problemas = []
        d = self.cfg.applio_dir
        if d is None or not (d / "core.py").exists():
            problemas.append(f"no encuentro Applio/core.py en {d} (corre scripts/instalar_motores.sh)")
        if self.cfg.modelo_pth is None or not self.cfg.modelo_pth.exists():
            problemas.append("falta VOZCLON_MODELO_PTH: el .pth que entrenaste en Applio")
        if self.cfg.modelo_index is None or not self.cfg.modelo_index.exists():
            problemas.append("falta VOZCLON_MODELO_INDEX: el .index del mismo entrenamiento")
        return problemas

    def _salida(self, p: Peticion) -> Path:
        return p.salida_dir / f"{p.voz_fuente.stem}_applio.wav"

    def comando(self, p: Peticion) -> tuple[list[str], Path | None]:
        argv = [
            self.cfg.applio_python, "core.py", "infer",
            "--input-path", str(p.voz_fuente),
            "--output-path", str(self._salida(p)),
            "--pth-path", str(self.cfg.modelo_pth),
            "--index-path", str(self.cfg.modelo_index),
            "--pitch", str(int(p.semitonos)),
            "--f0-method", p.extra.get("f0_metodo", self.f0_metodo),
            "--index-rate", str(p.extra.get("index_rate", self.index_rate)),
            "--protect", str(p.extra.get("protect", self.protect)),
            "--export-format", "WAV",
        ]
        return argv, self.cfg.applio_dir

    def localizar_salida(self, p: Peticion) -> Path:
        out = self._salida(p)
        if not out.exists():
            raise FileNotFoundError(f"Applio no generó {out}")
        return out
