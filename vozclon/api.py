"""API v2 (FastAPI). Reemplaza backend/main.py, cuyo /process no podía funcionar
(llamaba a convert_audio.py y configs/base.yaml, que no existen).

Uso:  uvicorn vozclon.api:app --port 8000
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .config import Config
from .motores import MOTORES, MOTORES_TTS, MotorNoDisponible, obtener_motor, obtener_tts, todos
from .pipeline import convertir_cancion, hablar

MAX_BYTES = 200 * 1024 * 1024
MAX_CARACTERES = 5000
_SEGURO = re.compile(r"[^A-Za-z0-9._-]+")


def nombre_seguro(nombre: str | None) -> str:
    """Evita rutas como ../../etc/passwd en el nombre subido."""
    base = Path(nombre or "cancion.wav").name
    limpio = _SEGURO.sub("_", base).strip("._") or "cancion.wav"
    return limpio[:120]


def crear_app(cfg: Config | None = None, separador=None, tts=None, embebedor=None) -> FastAPI:
    """tts: fábrica opcional nombre→motor (pruebas); embebedor: similitud de hablante opcional."""
    cfg = cfg or Config()
    cfg.asegurar_carpetas()
    app = FastAPI(title="vozclon v2", version="0.1.0")

    @app.get("/v2/salud")
    def salud():
        return {"ok": True}

    @app.get("/v2/motores")
    def motores():
        return [m.info() for m in todos(cfg)]

    @app.post("/v2/convertir")
    async def convertir(archivo: UploadFile = File(...), motor: str = Form("seedvc"),
                        semitonos: int | None = Form(None)):
        if motor not in MOTORES:
            raise HTTPException(400, f"motor debe ser uno de {list(MOTORES)}")
        datos = await archivo.read()
        if len(datos) > MAX_BYTES:
            raise HTTPException(413, "archivo demasiado grande")
        trabajo = uuid.uuid4().hex
        tdir = cfg.datos / "trabajos" / trabajo
        tdir.mkdir(parents=True)
        entrada = tdir / nombre_seguro(archivo.filename)
        entrada.write_bytes(datos)
        try:
            res = convertir_cancion(entrada, obtener_motor(motor, cfg), cfg, tdir,
                                    semitonos=semitonos, separador=separador)
        except MotorNoDisponible as e:
            raise HTTPException(503, str(e)) from e
        return {"trabajo": trabajo, "motor": motor, "semitonos": res.semitonos,
                "transposicion": res.transposicion, "rango_cancion": res.rango_cancion,
                "rango_voz": res.rango_voz, "avisos": res.avisos,
                "descargar": f"/v2/resultado/{trabajo}"}

    @app.post("/v2/hablar")
    def hablar_texto(texto: str = Form(...), motor: str = Form("qwen3tts")):
        if motor not in MOTORES_TTS:
            raise HTTPException(400, f"motor debe ser uno de {list(MOTORES_TTS)}")
        if not texto.strip() or len(texto) > MAX_CARACTERES:
            raise HTTPException(400, f"el texto debe tener entre 1 y {MAX_CARACTERES} caracteres")
        trabajo = uuid.uuid4().hex
        m = tts(motor) if tts else obtener_tts(motor, cfg)
        try:
            res = hablar(texto, m, cfg, cfg.datos / "trabajos" / trabajo, embebedor=embebedor)
        except MotorNoDisponible as e:
            raise HTTPException(503, str(e)) from e
        return {"trabajo": trabajo, "motor": motor, "calidad": res.calidad, "avisos": res.avisos,
                "descargar": f"/v2/resultado/{trabajo}?pista=voz"}

    @app.get("/v2/resultado/{trabajo}")
    def resultado(trabajo: str, pista: str = "mezcla"):
        if not re.fullmatch(r"[0-9a-f]{32}", trabajo) or pista not in ("mezcla", "voz_convertida", "voz"):
            raise HTTPException(400, "parámetros inválidos")
        ruta = cfg.datos / "trabajos" / trabajo / f"{pista}.wav"
        if not ruta.exists():
            raise HTTPException(404, "no existe")
        return FileResponse(ruta, media_type="audio/wav", filename=f"{pista}_{trabajo[:8]}.wav")

    return app


app = crear_app()
