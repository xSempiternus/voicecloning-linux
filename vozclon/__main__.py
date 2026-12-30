"""CLI:  python -m vozclon <comando>

  motores                          estado de Seed-VC, Applio y Qwen3-TTS
  rango ARCHIVO                    rango de notas de un audio (tu voz o una voz separada)
  transponer CANCION_VOZ TU_VOZ    semitonos sugeridos (--acapella para exacto)
  dataset ENTRADA SALIDA           prepara clips para entrenar y reporta minutos/rango
  convertir CANCION [--motor seedvc|applio] [--semitonos N] [--voz V --instrumental I]
  hablar "TEXTO" | --archivo T.txt [--salida S.wav]   texto → tu voz (Qwen3-TTS)
  calidad A.wav [B.wav ...] [--referencia TU_VOZ.wav]  pitidos, recorte y similitud; ordena
  dataset-tts ENTRADA SALIDA --referencia R.wav        train_raw.jsonl para el fine-tune
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from .config import Config
from .motores import MOTORES, MOTORES_TTS, MotorNoDisponible, obtener_motor, obtener_tts, todos


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vozclon")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("motores")
    s = sub.add_parser("rango"); s.add_argument("archivo", type=Path)
    s = sub.add_parser("transponer"); s.add_argument("cancion_voz", type=Path); s.add_argument("tu_voz", type=Path)
    s.add_argument("--acapella", action="store_true")
    s = sub.add_parser("dataset"); s.add_argument("entrada", type=Path); s.add_argument("salida", type=Path)
    s.add_argument("--umbral-db", type=float, default=-40.0)
    s = sub.add_parser("convertir"); s.add_argument("cancion", type=Path)
    s.add_argument("--motor", choices=list(MOTORES), default="seedvc")
    s.add_argument("--semitonos", type=int, default=None)
    s.add_argument("--voz", type=Path); s.add_argument("--instrumental", type=Path)
    s = sub.add_parser("hablar"); s.add_argument("texto", nargs="?")
    s.add_argument("--archivo", type=Path); s.add_argument("--salida", type=Path)
    s.add_argument("--motor", choices=list(MOTORES_TTS), default="qwen3tts")
    s.add_argument("--semilla", type=int); s.add_argument("--temperatura", type=float)
    s = sub.add_parser("calidad"); s.add_argument("audios", type=Path, nargs="+")
    s.add_argument("--referencia", type=Path)
    s = sub.add_parser("dataset-tts"); s.add_argument("entrada", type=Path); s.add_argument("salida", type=Path)
    s.add_argument("--referencia", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        return _ejecutar(a)
    except (MotorNoDisponible, ValueError, FileNotFoundError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _ejecutar(a: argparse.Namespace) -> int:
    cfg = Config()

    def imprimir(o):
        print(json.dumps(o, ensure_ascii=False, indent=2))

    if a.cmd == "motores":
        imprimir([m.info() for m in todos(cfg)])
    elif a.cmd == "rango":
        from .pipeline import rango_de_archivo
        r = rango_de_archivo(a.archivo)
        imprimir(r.a_dict() if r else {"error": "no detecté voz con tono"})
    elif a.cmd == "transponer":
        from .pipeline import rango_de_archivo
        from .tono import sugerir_transposicion
        rc, rv = rango_de_archivo(a.cancion_voz), rango_de_archivo(a.tu_voz)
        if not (rc and rv):
            imprimir({"error": "no detecté tono en uno de los archivos"}); return 1
        imprimir(sugerir_transposicion(rc, rv, con_instrumental=not a.acapella).a_dict())
    elif a.cmd == "dataset":
        from .dataset import preparar
        imprimir(preparar(a.entrada, a.salida, a.umbral_db))
    elif a.cmd == "convertir":
        from .pipeline import convertir_cancion
        pistas = (a.voz, a.instrumental) if a.voz and a.instrumental else None
        tdir = cfg.datos / "trabajos" / uuid.uuid4().hex
        res = convertir_cancion(a.cancion, obtener_motor(a.motor, cfg), cfg, tdir,
                                semitonos=a.semitonos, voz_e_instrumental=pistas)
        imprimir({"mezcla": str(res.mezcla), "semitonos": res.semitonos, "avisos": res.avisos})
    elif a.cmd == "hablar":
        import shutil

        from .calidad import embebedor_resemblyzer
        from .pipeline import hablar
        texto = a.archivo.read_text(encoding="utf-8") if a.archivo else (a.texto or "")
        extra = {k: v for k, v in (("semilla", a.semilla), ("temperatura", a.temperatura)) if v is not None}
        tdir = cfg.datos / "trabajos" / uuid.uuid4().hex
        res = hablar(texto, obtener_tts(a.motor, cfg), cfg, tdir, extra, embebedor_resemblyzer())
        voz = res.voz
        if a.salida:
            a.salida.parent.mkdir(parents=True, exist_ok=True)
            voz = Path(shutil.copyfile(res.voz, a.salida))
        imprimir({"voz": str(voz), "calidad": res.calidad, "avisos": res.avisos})
    elif a.cmd == "calidad":
        from .calidad import comparar, embebedor_resemblyzer
        emb = embebedor_resemblyzer() if a.referencia else None
        imprimir(comparar(a.audios, a.referencia, emb))
    elif a.cmd == "dataset-tts":
        from .dataset_tts import preparar_tts
        imprimir(preparar_tts(a.entrada, a.salida, a.referencia))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
