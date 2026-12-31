"""API v2 (FastAPI). Reemplaza backend/main.py, cuyo /process no podía funcionar
(llamaba a convert_audio.py y configs/base.yaml, que no existen).

Uso:  uvicorn vozclon.api:app --port 8000   y abre http://localhost:8000/v2/estudio
"""

from __future__ import annotations

import re
import threading
import uuid
from importlib.util import find_spec
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from . import audio, calidad
from .config import Config
from .motores import MOTORES, MOTORES_TTS, MotorNoDisponible, obtener_motor, obtener_tts, todos
from .pipeline import convertir_cancion, hablar, hablar_varias

MAX_BYTES = 200 * 1024 * 1024
MAX_BYTES_REFERENCIA = 50 * 1024 * 1024
MAX_CARACTERES = 5000
MAX_FRASES = 20
# Referencia de habla para Qwen3-TTS: 5-15 s recomendados (docs/TTS_QWEN3.md)
REF_MIN_S, REF_MAX_S = 5.0, 15.0
PAGINA_ESTUDIO = Path(__file__).resolve().parent / "estudio" / "index.html"
_SEGURO = re.compile(r"[^A-Za-z0-9._-]+")


def nombre_seguro(nombre: str | None) -> str:
    """Evita rutas como ../../etc/passwd en el nombre subido."""
    base = Path(nombre or "cancion.wav").name
    limpio = _SEGURO.sub("_", base).strip("._") or "cancion.wav"
    return limpio[:120]


def nota_referencia(ruta: Path, texto: str | None) -> dict:
    """Qué tan buena es una referencia de habla, antes de clonar con ella."""
    cal = calidad.evaluar(ruta)
    x, _ = audio.cargar(ruta, sr=None)
    nivel = round(audio.rms_db(x), 1)
    avisos = list(cal.avisos)
    if cal.duracion_s < REF_MIN_S:
        avisos.append(f"Dura {cal.duracion_s} s: el modelo pide entre {REF_MIN_S:.0f} y {REF_MAX_S:.0f} s.")
    elif cal.duracion_s > REF_MAX_S:
        avisos.append(f"Dura {cal.duracion_s} s: con más de {REF_MAX_S:.0f} s tarda más y no mejora; recórtala.")
    if nivel < -40:
        avisos.append(f"Se escucha muy bajo ({nivel} dB): acércate al micrófono.")
    if not (texto or "").strip():
        avisos.append("Sin la transcripción exacta se clona solo con el x-vector y se parece menos a ti.")
    return {"duracion_s": cal.duracion_s, "nivel_db": nivel, "pitido_tono_puro_pct": cal.pitido_tono_puro_pct,
            "zumbidos_hz": cal.zumbidos_hz, "recorte_pct": cal.recorte_pct, "avisos": avisos,
            "veredicto": "con problemas" if avisos else "lista"}


def crear_app(cfg: Config | None = None, separador=None, tts=None, embebedor=None) -> FastAPI:
    """tts: fábrica opcional nombre→motor (pruebas); embebedor: similitud de hablante opcional.

    Sin embebedor, la similitud usa Resemblyzer si está instalado (se carga la
    primera vez que hace falta).
    """
    cfg = cfg or Config()
    cfg.asegurar_carpetas()
    app = FastAPI(title="vozclon v2", version="0.1.0")

    # Referencia grabada en el estudio: si existe, manda sobre la de las variables de entorno.
    estudio = cfg.datos / "estudio"
    ref_wav, ref_txt = estudio / "referencia.wav", estudio / "referencia.txt"
    ref_config = (cfg.referencia_habla, cfg.referencia_habla_texto)

    def usar_referencia_estudio() -> None:
        if ref_wav.exists():
            cfg.referencia_habla = ref_wav
            cfg.referencia_habla_texto = ref_txt if ref_txt.exists() else None
        else:
            cfg.referencia_habla, cfg.referencia_habla_texto = ref_config

    usar_referencia_estudio()

    emb = {"cargado": embebedor is not None, "f": embebedor}
    candado = threading.Lock()

    def obtener_embebedor():
        with candado:
            if not emb["cargado"]:
                emb["f"] = calidad.embebedor_resemblyzer()
                emb["cargado"] = True
        return emb["f"]

    def embebedor_si_hay_referencia():
        ref = cfg.referencia_habla
        return obtener_embebedor() if ref is not None and ref.exists() else None

    def leer_audio_subido(datos: bytes, destino: Path) -> Path:
        """Guarda un audio subido como WAV mono; 400 si no se puede leer."""
        destino.parent.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_name(f".subida_{uuid.uuid4().hex}")
        tmp.write_bytes(datos)
        try:
            x, sr = audio.cargar(tmp, sr=None)
        except Exception as e:
            raise HTTPException(400, "no pude leer el audio: sube WAV, FLAC u OGG") from e
        finally:
            tmp.unlink(missing_ok=True)
        if len(x) < sr:
            raise HTTPException(400, "el audio dura menos de 1 segundo")
        return audio.guardar(destino, x, sr)

    @app.get("/", include_in_schema=False)
    def raiz():
        return RedirectResponse("/v2/estudio")

    @app.get("/v2/estudio", response_class=HTMLResponse)
    def pagina_estudio():
        """Graba tu referencia, prueba frases con tu voz y mira la nota de calidad."""
        return HTMLResponse(PAGINA_ESTUDIO.read_text(encoding="utf-8"))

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
            res = hablar(texto, m, cfg, cfg.datos / "trabajos" / trabajo, embebedor=embebedor_si_hay_referencia())
        except MotorNoDisponible as e:
            raise HTTPException(503, str(e)) from e
        return {"trabajo": trabajo, "motor": motor, "calidad": res.calidad, "avisos": res.avisos,
                "descargar": f"/v2/resultado/{trabajo}?pista=voz"}

    @app.get("/v2/referencia")
    def ver_referencia():
        ref = cfg.referencia_habla
        if ref is None or not ref.exists():
            return {"hay": False, "origen": None}
        txt = cfg.referencia_habla_texto
        texto = txt.read_text(encoding="utf-8").strip() if txt is not None and txt.exists() else ""
        return {"hay": True, "origen": "estudio" if ref == ref_wav else "configuración",
                "texto": texto, "nota": nota_referencia(ref, texto), "escuchar": "/v2/referencia/audio"}

    @app.get("/v2/referencia/audio")
    def audio_referencia():
        ref = cfg.referencia_habla
        if ref is None or not ref.exists():
            raise HTTPException(404, "no hay referencia")
        return FileResponse(ref, media_type="audio/wav", filename="referencia.wav")

    @app.post("/v2/referencia")
    async def subir_referencia(archivo: UploadFile = File(...), texto: str = Form("")):
        datos = await archivo.read()
        if len(datos) > MAX_BYTES_REFERENCIA:
            raise HTTPException(413, "archivo demasiado grande")
        texto = texto.strip()
        if len(texto) > MAX_CARACTERES:
            raise HTTPException(400, f"la transcripción pasa de {MAX_CARACTERES} caracteres")
        nuevo = leer_audio_subido(datos, estudio / "referencia_nueva.wav")
        nuevo.replace(ref_wav)
        if texto:
            ref_txt.write_text(texto + "\n", encoding="utf-8")
        else:
            ref_txt.unlink(missing_ok=True)
        usar_referencia_estudio()
        return ver_referencia()

    @app.delete("/v2/referencia")
    def borrar_referencia():
        """Borra la grabada en el estudio y vuelve a la de las variables de entorno, si hay."""
        ref_wav.unlink(missing_ok=True)
        ref_txt.unlink(missing_ok=True)
        usar_referencia_estudio()
        return ver_referencia()

    @app.post("/v2/calidad")
    async def medir_calidad(archivo: UploadFile = File(...)):
        """Nota de calidad de cualquier audio, comparado con tu referencia actual."""
        datos = await archivo.read()
        if len(datos) > MAX_BYTES:
            raise HTTPException(413, "archivo demasiado grande")
        tdir = cfg.datos / "trabajos" / uuid.uuid4().hex
        ruta = leer_audio_subido(datos, tdir / "medido.wav")
        ref = cfg.referencia_habla if cfg.referencia_habla and cfg.referencia_habla.exists() else None
        cal = calidad.evaluar(ruta, ref, embebedor_si_hay_referencia()).a_dict()
        cal["archivo"] = nombre_seguro(archivo.filename)
        return cal

    @app.post("/v2/estudio/hablar")
    def estudio_hablar(texto: str = Form(...), motor: str = Form("qwen3tts")):
        """Una frase por línea, todas con una sola carga del modelo (issue #3)."""
        if motor not in MOTORES_TTS:
            raise HTTPException(400, f"motor debe ser uno de {list(MOTORES_TTS)}")
        frases = [f.strip() for f in texto.splitlines() if f.strip()]
        if not frases or len(texto) > MAX_CARACTERES:
            raise HTTPException(400, f"escribe entre 1 y {MAX_CARACTERES} caracteres")
        if len(frases) > MAX_FRASES:
            raise HTTPException(400, f"máximo {MAX_FRASES} frases por tanda")
        m = tts(motor) if tts else obtener_tts(motor, cfg)
        problemas = m.verificar()
        if problemas:
            raise HTTPException(503, "; ".join(problemas))
        trabajo = uuid.uuid4().hex
        try:
            res = hablar_varias(frases, m, cfg, cfg.datos / "trabajos" / trabajo,
                                embebedor=embebedor_si_hay_referencia())
        except MotorNoDisponible as e:
            raise HTTPException(503, str(e)) from e
        return {"trabajo": trabajo, "motor": motor, "frases": [
            {"n": i, "texto": f, "calidad": r.calidad, "avisos": r.avisos,
             "descargar": f"/v2/resultado/{trabajo}/{i}"}
            for i, (f, r) in enumerate(zip(frases, res), 1)]}

    @app.get("/v2/resultado/{trabajo}/{n}")
    def resultado_frase(trabajo: str, n: str):
        if not re.fullmatch(r"[0-9a-f]{32}", trabajo) or not re.fullmatch(r"[0-9]{1,2}", n) \
                or not 1 <= int(n) <= MAX_FRASES:
            raise HTTPException(400, "parámetros inválidos")
        n = int(n)
        ruta = cfg.datos / "trabajos" / trabajo / f"{n:02d}" / "voz.wav"
        if not ruta.exists():
            raise HTTPException(404, "no existe")
        return FileResponse(ruta, media_type="audio/wav", filename=f"frase_{n:02d}_{trabajo[:8]}.wav")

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
