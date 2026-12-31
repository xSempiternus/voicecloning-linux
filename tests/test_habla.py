"""Pipeline de habla (texto → voz), API /v2/hablar, dataset de fine-tune y CLI de calidad."""

import json

import pytest

from conftest import SR, seno
from test_calidad import voz
from vozclon import audio
from vozclon.config import Config
from vozclon.dataset_tts import preparar_tts
from vozclon.motores.base import Motor
from vozclon.pipeline import hablar


class TTSFalso(Motor):
    """Lee el texto y 'habla' 0.1 s por carácter; con pitido=True devuelve un tono puro."""
    nombre = "qwen3tts"

    def __init__(self, pitido=False):
        self.pitido, self.textos = pitido, []

    def verificar(self):
        return []

    def comando(self, p):
        return ["true"], None

    def localizar_salida(self, p):
        return p.salida_dir / "tts.wav"

    def avisos(self):
        return ["aviso del motor"]

    def convertir(self, p, timeout=None):
        texto = p.voz_fuente.read_text(encoding="utf-8")
        self.textos.append(texto)
        seg = max(1.0, 0.1 * len(texto))
        x = seno(200, seg, 24000, 0.9) if self.pitido else voz(seg=seg)
        sr = 24000 if self.pitido else 16000
        return audio.guardar(p.salida_dir / "tts.wav", x, sr)


@pytest.fixture
def cfg(tmp_path):
    return Config(datos=tmp_path / "datos", referencia_habla=None)


def test_hablar_limpio(cfg, tmp_path):
    m = TTSFalso()
    res = hablar("  Hola, soy Nico.  ", m, cfg, tmp_path / "t")
    assert m.textos == ["Hola, soy Nico."]
    assert res.voz.exists() and res.calidad["veredicto"] == "limpio"
    assert abs(audio.rms_db(audio.cargar(res.voz, sr=None)[0]) + 20) < 1.0
    rep = json.loads(res.reporte.read_text())
    assert rep["motor"] == "qwen3tts" and rep["avisos"] == ["aviso del motor"]


def test_hablar_detecta_pitido(cfg, tmp_path):
    res = hablar("Prueba.", TTSFalso(pitido=True), cfg, tmp_path / "t")
    assert res.calidad["veredicto"] == "con problemas"
    assert any("tono casi puro" in a for a in res.avisos)


def test_hablar_texto_vacio(cfg, tmp_path):
    with pytest.raises(ValueError):
        hablar("   ", TTSFalso(), cfg, tmp_path / "t")


def test_api_hablar(cfg):
    from fastapi.testclient import TestClient
    from vozclon import api

    c = TestClient(api.crear_app(cfg, tts=lambda n: TTSFalso()))
    assert "qwen3tts" in {m["nombre"] for m in c.get("/v2/motores").json()}
    r = c.post("/v2/hablar", data={"texto": "Hola, soy Nico."})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["calidad"]["veredicto"] == "limpio"
    d = c.get(j["descargar"])
    assert d.status_code == 200 and d.content[:4] == b"RIFF"
    assert c.post("/v2/hablar", data={"texto": "x" * 5001}).status_code == 400
    assert c.post("/v2/hablar", data={"texto": "hola", "motor": "seedvc"}).status_code == 400


def test_api_hablar_sin_instalar_da_503(cfg, tmp_path):
    from fastapi.testclient import TestClient
    from vozclon import api

    cfg.qwen_python = str(tmp_path / "no" / "python")
    r = TestClient(api.crear_app(cfg)).post("/v2/hablar", data={"texto": "hola"})
    assert r.status_code == 503 and "instalar_qwen3tts" in r.json()["detail"]


def test_dataset_tts(tmp_path):
    crudo = tmp_path / "crudo"; crudo.mkdir()
    audio.guardar(crudo / "f1.wav", voz(seg=4), 16000); (crudo / "f1.txt").write_text("Hola,\n soy  Nico.")
    audio.guardar(crudo / "f2.wav", voz(seg=3), 16000)                      # sin transcripción
    audio.guardar(crudo / "f3.wav", voz(seg=20), 16000); (crudo / "f3.txt").write_text("muy largo")
    ref = audio.guardar(tmp_path / "ref.wav", voz(seg=8), 16000)
    rep = preparar_tts(crudo, tmp_path / "ds", ref)
    assert rep["clips"] == 1 and rep["sin_transcripcion"] == ["f2.wav"]
    assert rep["descartados"][0].startswith("f3.wav")
    filas = [json.loads(l) for l in (tmp_path / "ds" / "train_raw.jsonl").read_text().splitlines()]
    assert filas[0]["text"] == "Hola, soy Nico."
    assert filas[0]["ref_audio"].endswith("referencia.wav")
    assert audio.cargar(filas[0]["audio"], sr=None)[1] == 24000


def test_cli_calidad(tmp_path, capsys):
    from vozclon.__main__ import main

    a = audio.guardar(tmp_path / "sovits.wav", seno(150, 2, 16000), 16000)
    b = audio.guardar(tmp_path / "qwen.wav", voz(seg=2), 16000)
    assert main(["calidad", str(a), str(b)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r[0]["archivo"].endswith("qwen.wav") and r[1]["veredicto"] == "con problemas"


class TTSLoteFalso(TTSFalso):
    """Como TTSFalso, pero genera todas las frases en una sola llamada (como Qwen3TTS)."""

    def __init__(self):
        super().__init__()
        self.llamadas = 0

    def salidas(self, p):
        return [p.salida_dir / f"tts_{i:02d}.wav" for i in range(1, len(p.extra["textos"]) + 1)]

    def convertir(self, p, timeout=None):
        self.llamadas += 1
        for t, salida in zip(p.extra["textos"], self.salidas(p)):
            texto = t.read_text(encoding="utf-8")
            self.textos.append(texto)
            audio.guardar(salida, voz(seg=max(1.0, 0.1 * len(texto))), 16000)
        return self.salidas(p)[0]


def test_hablar_varias_una_sola_llamada(cfg, tmp_path):
    from vozclon.pipeline import hablar_varias

    m = TTSLoteFalso()
    res = hablar_varias(["Uno.", "  ", "Dos frases aquí."], m, cfg, tmp_path / "t")
    assert m.llamadas == 1 and m.textos == ["Uno.", "Dos frases aquí."]
    assert [r.voz for r in res] == [tmp_path / "t" / "01" / "voz.wav", tmp_path / "t" / "02" / "voz.wav"]
    assert all(r.calidad["veredicto"] == "limpio" for r in res)
    assert json.loads(res[1].reporte.read_text())["caracteres"] == len("Dos frases aquí.")


def test_hablar_varias_motor_sin_lote(cfg, tmp_path):
    from vozclon.pipeline import hablar_varias

    m = TTSFalso()
    res = hablar_varias(["Uno.", "Dos."], m, cfg, tmp_path / "t")
    assert m.textos == ["Uno.", "Dos."] and len(res) == 2


def test_cli_hablar_lineas(cfg, tmp_path, monkeypatch, capsys):
    from vozclon import __main__ as cli

    m = TTSLoteFalso()
    monkeypatch.setattr(cli, "obtener_tts", lambda nombre, c: m)
    monkeypatch.setattr(cli, "Config", lambda: cfg)
    monkeypatch.setattr("vozclon.calidad.embebedor_resemblyzer", lambda: None)
    frases = tmp_path / "frases.txt"
    frases.write_text("Nos vemos mañana.\n\nHoy les muestro mi proyecto.\n", encoding="utf-8")
    assert cli.main(["hablar", "--lineas", str(frases), "--salida-dir", str(tmp_path / "wavs")]) == 0
    salida = json.loads(capsys.readouterr().out)
    assert m.llamadas == 1
    assert [s["voz"] for s in salida] == [str(tmp_path / "wavs" / "01.wav"), str(tmp_path / "wavs" / "02.wav")]
    assert (tmp_path / "wavs" / "02.wav").exists()
