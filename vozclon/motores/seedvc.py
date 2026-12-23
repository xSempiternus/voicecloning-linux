"""Motor A: Seed-VC (zero-shot). Convierte con 10-30 s de tu voz, sin entrenar.

Argumentos según el README de github.com/Plachtaa/seed-vc (inference.py):
--source --target --output --diffusion-steps --f0-condition --semi-tone-shift
--auto-f0-adjust --checkpoint --config --fp16. Para canto: --f0-condition True
(usa el modelo seed-uvit-whisper-base, 44.1 kHz) y 30-50 pasos de difusión.
Nota: el repo quedó archivado en nov-2025; fija el commit al instalar.
"""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from .base import Motor, Peticion, archivo_mas_reciente


class SeedVC(Motor):
    nombre = "seedvc"
    descripcion = "Seed-VC zero-shot (canto con F0), sin entrenamiento"

    def __init__(self, cfg: Config, pasos_difusion: int = 40, fp16: bool = True):
        self.cfg = cfg
        self.pasos = pasos_difusion
        self.fp16 = fp16

    def verificar(self) -> list[str]:
        problemas = []
        d = self.cfg.seedvc_dir
        if d is None or not (d / "inference.py").exists():
            problemas.append(f"no encuentro seed-vc/inference.py en {d} (corre scripts/instalar_motores.sh)")
        if self.cfg.referencia is None or not self.cfg.referencia.exists():
            problemas.append("falta VOZCLON_REFERENCIA: un wav limpio de 10-30 s de tu voz")
        if self.cfg.seedvc_checkpoint and not self.cfg.seedvc_checkpoint.exists():
            problemas.append(f"checkpoint de fine-tune no existe: {self.cfg.seedvc_checkpoint}")
        return problemas

    def comando(self, p: Peticion) -> tuple[list[str], Path | None]:
        argv = [
            self.cfg.seedvc_python, "inference.py",
            "--source", str(p.voz_fuente),
            "--target", str(self.cfg.referencia),
            "--output", str(p.salida_dir),
            "--diffusion-steps", str(p.extra.get("pasos_difusion", self.pasos)),
            "--f0-condition", "True",
            "--auto-f0-adjust", "False",
            "--semi-tone-shift", str(int(p.semitonos)),
            "--fp16", str(bool(p.extra.get("fp16", self.fp16))),
        ]
        if self.cfg.seedvc_checkpoint:
            argv += ["--checkpoint", str(self.cfg.seedvc_checkpoint)]
        if self.cfg.seedvc_config:
            argv += ["--config", str(self.cfg.seedvc_config)]
        return argv, self.cfg.seedvc_dir

    def localizar_salida(self, p: Peticion) -> Path:
        return archivo_mas_reciente(p.salida_dir)
