"""Estudio en el navegador (/v2/estudio): referencia, frases y nota de calidad (issue #5)."""

import io

import numpy as np
import pytest
import soundfile as sf

from conftest import seno
from test_calidad import voz
from test_habla import TTSFalso
from vozclon import audio
from vozclon.config import Config


def wav_bytes(x, sr=16000):
    b = io.BytesIO()
    sf.write(b, x, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def emb_falso(x, sr):
    """Embedding de juguete: espectro grueso. Basta para que la similitud no sea None."""
    e = np.abs(np.fft.rfft(x[: sr * 2], n=4096))[:64]
    return e / (np.linalg.norm(e) + 1e-12)


@pytest.fixture
def cliente(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from vozclon import api

    for var in ("VOZCLON_REFERENCIA_HABLA", "VOZCLON_REFERENCIA_HABLA_TEXTO"):
        monkeypatch.delenv(var, raising=False)
    cfg = Config(datos=tmp_path / "datos", referencia_habla=None, referencia_habla_texto=None)
    return TestClient(api.crear_app(cfg, tts=lambda n: TTSFalso(), embebedor=emb_falso)), cfg


def test_sin_referencia(cliente):
    c, _ = cliente
    assert c.get("/v2/referencia").json() == {"hay": False, "origen": None}
    assert c.get("/v2/referencia/audio").status_code == 404


def test_subir_referencia_y_nota(cliente):
    c, cfg = cliente
    r = c.post("/v2/referencia", files={"archivo": ("mi voz.wav", wav_bytes(voz(seg=8)))},
               data={"texto": "  Hola, soy Nico.  "})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["hay"] and j["origen"] == "estudio" and j["texto"] == "Hola, soy Nico."
    assert j["nota"]["veredicto"] == "lista", j["nota"]
    assert 7.9 < j["nota"]["duracion_s"] < 8.1
    # el motor TTS la usa sin variables de entorno
    assert cfg.referencia_habla.name == "referencia.wav"
    assert cfg.referencia_habla_texto.read_text(encoding="utf-8").strip() == "Hola, soy Nico."
    a = c.get(j["escuchar"])
    assert a.status_code == 200 and a.content[:4] == b"RIFF"


def test_referencia_corta_baja_y_sin_texto_avisa(cliente):
    c, cfg = cliente
    r = c.post("/v2/referencia", files={"archivo": ("r.wav", wav_bytes(voz(seg=3) * 0.005))})
    nota = r.json()["nota"]
    assert nota["veredicto"] == "con problemas"
    texto = " ".join(nota["avisos"])
    assert "entre 5 y 15 s" in texto and "muy bajo" in texto and "transcripción" in texto
    assert cfg.referencia_habla_texto is None


def test_referencia_con_pitido_avisa(cliente):
    c, _ = cliente
    r = c.post("/v2/referencia", files={"archivo": ("r.wav", wav_bytes(seno(1000, 8, 16000), 16000))},
               data={"texto": "Hola."})
    assert any("tono casi puro" in a for a in r.json()["nota"]["avisos"])


def test_subida_invalida(cliente):
    c, cfg = cliente
    assert c.post("/v2/referencia", files={"archivo": ("x.wav", b"no soy audio")}).status_code == 400
    corto = wav_bytes(voz(seg=0.5))
    assert c.post("/v2/referencia", files={"archivo": ("x.wav", corto)}).status_code == 400
    assert cfg.referencia_habla is None  # nada a medio guardar
    assert not list((cfg.datos / "estudio").glob(".subida_*"))


def test_borrar_vuelve_a_la_configuracion(tmp_path):
    from fastapi.testclient import TestClient
    from vozclon import api

    ref_env = audio.guardar(tmp_path / "env.wav", voz(seg=6), 16000)
    cfg = Config(datos=tmp_path / "datos", referencia_habla=ref_env, referencia_habla_texto=None)
    c = TestClient(api.crear_app(cfg, tts=lambda n: TTSFalso(), embebedor=emb_falso))
    assert c.get("/v2/referencia").json()["origen"] == "configuración"
    c.post("/v2/referencia", files={"archivo": ("r.wav", wav_bytes(voz(seg=7)))}, data={"texto": "Hola."})
    assert c.get("/v2/referencia").json()["origen"] == "estudio"
    # al reiniciar la API, la grabada en el estudio sigue mandando
    cfg2 = Config(datos=tmp_path / "datos", referencia_habla=ref_env, referencia_habla_texto=None)
    c2 = TestClient(api.crear_app(cfg2, tts=lambda n: TTSFalso(), embebedor=emb_falso))
    assert c2.get("/v2/referencia").json()["origen"] == "estudio"
    j = c2.delete("/v2/referencia").json()
    assert j["origen"] == "configuración" and cfg2.referencia_habla == ref_env


def test_medir_calidad_compara_con_tu_voz(cliente):
    c, _ = cliente
    sin_ref = c.post("/v2/calidad", files={"archivo": ("../x.wav", wav_bytes(voz(seg=3)))}).json()
    assert sin_ref["similitud"] is None and sin_ref["archivo"] == "x.wav"
    c.post("/v2/referencia", files={"archivo": ("r.wav", wav_bytes(voz(seg=8)))}, data={"texto": "Hola."})
    j = c.post("/v2/calidad", files={"archivo": ("x.wav", wav_bytes(voz(seg=3)))}).json()
    assert j["similitud"] is not None and j["similitud"] > 0.9
    assert j["veredicto"] == "limpio"
