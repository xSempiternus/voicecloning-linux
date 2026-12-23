"""CLI:  python -m vozclon <comando>

  motores                          estado de Seed-VC y Applio
  rango ARCHIVO                    rango de notas de un audio (tu voz o una voz separada)
  transponer CANCION_VOZ TU_VOZ    semitonos sugeridos (--acapella para exacto)
  dataset ENTRADA SALIDA           prepara clips para entrenar y reporta minutos/rango
  convertir CANCION [--motor seedvc|applio] [--semitonos N] [--voz V --instrumental I]
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from .config import Config
from .motores import MOTORES, obtener_motor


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
    a = ap.parse_args(argv)
    cfg = Config()

    def imprimir(o):
        print(json.dumps(o, ensure_ascii=False, indent=2))

    if a.cmd == "motores":
        imprimir([obtener_motor(n, cfg).info() for n in MOTORES])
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
