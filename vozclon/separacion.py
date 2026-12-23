"""Separación voz/instrumental con Demucs (htdemucs, dos pistas).

Corrige el bug del backend anterior: backend/separate_vocals.py borraba el
instrumental si no se pasaba --keep_instrumental, y /process no lo pasaba, así
que la mezcla final fallaba.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def comando_demucs(entrada: Path, salida_dir: Path, modelo: str = "htdemucs",
                   python: str = sys.executable) -> list[str]:
    return [python, "-m", "demucs", "--two-stems", "vocals", "-n", modelo,
            "--out", str(salida_dir), str(entrada)]


def separar(entrada: Path, salida_dir: Path, modelo: str = "htdemucs") -> tuple[Path, Path]:
    """Devuelve (voz, instrumental) en salida_dir/voz.wav y salida_dir/instrumental.wav."""
    salida_dir.mkdir(parents=True, exist_ok=True)
    tmp = salida_dir / "_demucs"
    subprocess.run(comando_demucs(entrada, tmp, modelo), check=True)
    base = tmp / modelo / entrada.stem
    voz, inst = salida_dir / "voz.wav", salida_dir / "instrumental.wav"
    shutil.move(str(base / "vocals.wav"), voz)
    shutil.move(str(base / "no_vocals.wav"), inst)
    shutil.rmtree(tmp, ignore_errors=True)
    return voz, inst
