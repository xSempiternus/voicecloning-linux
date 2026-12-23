import json

import pytest

from conftest import SR, MotorFalso, seno
from vozclon import audio, motores
from vozclon.config import Config
from vozclon.pipeline import convertir_cancion


def separador_falso(cancion, destino):
    """Voz de la canción en 440 Hz (aguda) + instrumental grave."""
    v = audio.guardar(destino / "voz.wav", seno(440, 3), SR)
    i = audio.guardar(destino / "instrumental.wav", seno(110, 3, amp=0.3), SR)
    return v, i


@pytest.fixture
def cfg(tmp_path):
    ref = audio.guardar(tmp_path / "mi_voz.wav", seno(220, 3), SR)  # tu voz, una octava abajo
    return Config(datos=tmp_path / "datos", referencia=ref)


def test_pipeline_transpone_una_octava(cfg, tmp_path, motor_falso):
    res = convertir_cancion(tmp_path / "c.wav", motor_falso, cfg, tmp_path / "t",
                            separador=separador_falso)
    assert res.semitonos == -12
    assert motor_falso.peticiones[0].semitonos == -12
    assert res.mezcla.exists() and res.voz_convertida.exists()
    rep = json.loads(res.reporte.read_text())
    assert rep["motor"] == "falso" and rep["transposicion"]["por_octava"] == -12


def test_pipeline_avisa_si_semitonos_no_octava(cfg, tmp_path, motor_falso):
    res = convertir_cancion(tmp_path / "c.wav", motor_falso, cfg, tmp_path / "t",
                            semitonos=-3, separador=separador_falso)
    assert res.semitonos == -3 and any("desafina" in a for a in res.avisos)


def test_api(cfg, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from vozclon import api

    monkeypatch.setitem(motores.MOTORES, "falso", MotorFalso)
    monkeypatch.setattr(api, "MOTORES", motores.MOTORES)
    app = api.crear_app(cfg, separador=separador_falso)
    c = TestClient(app)
    assert c.get("/v2/salud").json() == {"ok": True}
    nombres = [m["nombre"] for m in c.get("/v2/motores").json()]
    assert {"seedvc", "applio"} <= set(nombres)

    wav = audio.guardar(tmp_path / "cancion.wav", seno(440, 2), SR).read_bytes()
    r = c.post("/v2/convertir", files={"archivo": ("../../evil name.wav", wav, "audio/wav")},
               data={"motor": "falso"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["semitonos"] == -12
    trabajo_dir = cfg.datos / "trabajos" / j["trabajo"]
    assert (trabajo_dir / "evil_name.wav").exists()  # nombre saneado, dentro del trabajo
    d = c.get(j["descargar"])
    assert d.status_code == 200 and d.content[:4] == b"RIFF"
    assert c.get("/v2/resultado/..%2F..").status_code in (400, 404)


def test_api_motor_no_instalado_da_503(cfg, tmp_path):
    from fastapi.testclient import TestClient
    from vozclon import api
    cfg.seedvc_dir = tmp_path / "no_existe"
    c = TestClient(api.crear_app(cfg, separador=separador_falso))
    wav = audio.guardar(tmp_path / "c.wav", seno(440, 1), SR).read_bytes()
    r = c.post("/v2/convertir", files={"archivo": ("c.wav", wav)}, data={"motor": "seedvc"})
    assert r.status_code == 503 and "inference.py" in r.json()["detail"]


def test_nombre_seguro():
    from vozclon.api import nombre_seguro
    assert nombre_seguro("../../etc/passwd") == "passwd"
    assert nombre_seguro(None) == "cancion.wav"
    assert "/" not in nombre_seguro("a/b\\c d.wav")
