"""Canción completa → tu voz cantándola.

1. Separar voz e instrumental (Demucs), o usar pistas ya separadas.
2. Medir el rango de la melodía y el tuyo, y sugerir transposición (solo octavas
   si se mezcla con el instrumental original).
3. Convertir la voz con el motor elegido (Seed-VC o Applio).
4. Igualar volumen y mezclar con el instrumental.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import audio, tono
from .config import Config
from .motores import Motor, Peticion

Separador = Callable[[Path, Path], tuple[Path, Path]]


@dataclass
class Resultado:
    mezcla: Path
    voz_convertida: Path
    semitonos: int
    rango_cancion: dict | None
    rango_voz: dict | None
    transposicion: dict | None
    reporte: Path | None = None
    avisos: list[str] = field(default_factory=list)


def rango_de_archivo(ruta: Path) -> tono.Rango | None:
    x, sr = audio.cargar(ruta, sr=16000)  # 16 kHz basta para F0 y es 3x más rápido
    return tono.rango(tono.f0_yin(x, sr, marco=1024, salto=256))


def convertir_cancion(cancion: Path, motor: Motor, cfg: Config, trabajo_dir: Path,
                      semitonos: int | None = None, separador: Separador | None = None,
                      voz_e_instrumental: tuple[Path, Path] | None = None,
                      ganancia_voz_db: float = 0.0) -> Resultado:
    trabajo_dir.mkdir(parents=True, exist_ok=True)
    avisos: list[str] = []

    if voz_e_instrumental:
        voz, inst = voz_e_instrumental
    else:
        if separador is None:
            from .separacion import separar as separador  # import perezoso: requiere demucs
        voz, inst = separador(cancion, trabajo_dir)

    r_cancion = rango_de_archivo(voz)
    r_voz = None
    if cfg.rango_voz:
        lo, hi = cfg.rango_voz
        r_voz = tono.Rango(lo, (lo * hi) ** 0.5, hi, 100.0)
    elif cfg.referencia and cfg.referencia.exists():
        r_voz = rango_de_archivo(cfg.referencia)

    transp = None
    if semitonos is None:
        if r_cancion and r_voz:
            transp = tono.sugerir_transposicion(r_cancion, r_voz, con_instrumental=True)
            semitonos = transp.semitonos
            if transp.cobertura_pct < 70:
                avisos.append(transp.motivo)
        else:
            semitonos = 0
            avisos.append("Sin rango de tu voz: no transpongo. Define VOZCLON_REFERENCIA o rango_voz.")
    elif semitonos % 12:
        avisos.append("Transponer sin múltiplo de 12 desafina la voz respecto al instrumental original.")

    convertida = motor.convertir(Peticion(voz, trabajo_dir / "salida_motor", semitonos))

    v, sr = audio.cargar(convertida)
    i, _ = audio.cargar(inst, sr=sr)
    v_orig, _ = audio.cargar(voz, sr=sr)
    # la voz convertida queda al mismo nivel que la voz original de la canción
    v = audio.normalizar_rms(v, audio.rms_db(v_orig))
    mezcla = audio.guardar(trabajo_dir / "mezcla.wav", audio.mezclar(v, i, ganancia_voz_db), sr)
    voz_final = audio.guardar(trabajo_dir / "voz_convertida.wav", v, sr)

    res = Resultado(mezcla, voz_final, int(semitonos),
                    r_cancion.a_dict() if r_cancion else None,
                    r_voz.a_dict() if r_voz else None,
                    transp.a_dict() if transp else None, avisos=avisos)
    rep = trabajo_dir / "reporte.json"
    rep.write_text(json.dumps({**{k: v for k, v in res.__dict__.items() if k not in ("mezcla", "voz_convertida", "reporte")},
                               "motor": motor.nombre}, ensure_ascii=False, indent=2))
    res.reporte = rep
    return res


@dataclass
class ResultadoHabla:
    voz: Path
    calidad: dict
    reporte: Path
    avisos: list[str] = field(default_factory=list)


def _cerrar_habla(salida: Path, nombre_motor: str, texto: str, avisos_motor: list[str], cfg: Config,
                  carpeta: Path, embebedor) -> ResultadoHabla:
    """Nivela a -20 dB RMS, mide calidad y deja voz.wav + reporte.json en `carpeta`."""
    from . import calidad

    x, sr = audio.cargar(salida, sr=None)
    voz = audio.guardar(carpeta / "voz.wav", audio.normalizar_rms(x, -20.0), sr)
    cal = calidad.evaluar(voz, cfg.referencia_habla, embebedor).a_dict()
    avisos = list(avisos_motor) + cal["avisos"]
    rep = carpeta / "reporte.json"
    rep.write_text(json.dumps({"motor": nombre_motor, "caracteres": len(texto), "calidad": cal,
                               "avisos": avisos}, ensure_ascii=False, indent=2))
    return ResultadoHabla(voz, cal, rep, avisos)


def hablar(texto: str, motor: Motor, cfg: Config, trabajo_dir: Path, extra: dict | None = None,
           embebedor=None) -> ResultadoHabla:
    """Texto → tu voz con un motor TTS, nivelada a -20 dB RMS y con su reporte de calidad."""
    texto = texto.strip()
    if not texto:
        raise ValueError("El texto está vacío.")
    trabajo_dir.mkdir(parents=True, exist_ok=True)
    entrada = trabajo_dir / "texto.txt"
    entrada.write_text(texto, encoding="utf-8")
    salida = motor.convertir(Peticion(entrada, trabajo_dir / "salida_motor", extra=dict(extra or {})))
    avisos = list(getattr(motor, "avisos", lambda: [])())
    return _cerrar_habla(salida, motor.nombre, texto, avisos, cfg, trabajo_dir, embebedor)


def hablar_varias(textos: list[str], motor: Motor, cfg: Config, trabajo_dir: Path,
                  extra: dict | None = None, embebedor=None) -> list[ResultadoHabla]:
    """Varias frases → un audio por frase, cargando el modelo una sola vez (issue #3).

    Si el motor sabe generar en lote (tiene `salidas`), todas van en una sola
    llamada; si no, se llama una vez por frase. Cada frase queda en
    trabajo_dir/NN/ con su voz.wav y reporte.json.
    """
    textos = [t.strip() for t in textos if t.strip()]
    if not textos:
        raise ValueError("No hay frases: el texto está vacío.")
    if len(textos) == 1 or not hasattr(motor, "salidas"):
        return [hablar(t, motor, cfg, trabajo_dir / f"{i:02d}", extra, embebedor)
                for i, t in enumerate(textos, 1)]
    trabajo_dir.mkdir(parents=True, exist_ok=True)
    entradas = []
    for i, t in enumerate(textos, 1):
        (trabajo_dir / f"{i:02d}").mkdir(exist_ok=True)
        entrada = trabajo_dir / f"{i:02d}" / "texto.txt"
        entrada.write_text(t, encoding="utf-8")
        entradas.append(entrada)
    pet = Peticion(entradas[0], trabajo_dir / "salida_motor", extra={**(extra or {}), "textos": entradas})
    motor.convertir(pet)
    avisos = list(getattr(motor, "avisos", lambda: [])())
    return [_cerrar_habla(salida, motor.nombre, t, avisos, cfg, trabajo_dir / f"{i:02d}", embebedor)
            for i, (t, salida) in enumerate(zip(textos, motor.salidas(pet)), 1)]
