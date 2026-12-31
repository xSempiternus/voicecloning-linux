from pathlib import Path

import pytest

from vozclon.config import Config
from vozclon.motores import MotorNoDisponible, Peticion, Qwen3TTS, obtener_motor, obtener_tts
from vozclon.motores.qwen3tts_runner import dividir_texto


def cfg_tts(tmp_path, **kw):
    py = tmp_path / "venv" / "bin" / "python"
    py.parent.mkdir(parents=True); py.touch()
    c = Config(datos=tmp_path / "datos", qwen_python=str(py), referencia_habla=None,
               referencia_habla_texto=None, tts_hablante=None,
               tts_modelo="Qwen/Qwen3-TTS-12Hz-1.7B-Base", tts_idioma="spanish")
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_zero_shot_con_transcripcion_usa_icl(tmp_path):
    ref, txt = tmp_path / "ref.wav", tmp_path / "ref.txt"
    ref.touch(); txt.write_text("Hola, soy Nico.")
    m = Qwen3TTS(cfg_tts(tmp_path, referencia_habla=ref, referencia_habla_texto=txt))
    assert m.verificar() == [] and m.avisos() == []
    argv, _ = m.comando(Peticion(tmp_path / "texto.txt", tmp_path / "out", extra={"semilla": 7}))
    assert argv[1].endswith("qwen3tts_runner.py")
    assert argv[argv.index("--referencia") + 1] == str(ref)
    assert argv[argv.index("--referencia-texto") + 1] == str(txt)
    assert argv[argv.index("--idioma") + 1] == "spanish"
    assert argv[argv.index("--semilla") + 1] == "7"
    assert "--hablante" not in argv


def test_zero_shot_sin_transcripcion_avisa(tmp_path):
    ref = tmp_path / "ref.wav"; ref.touch()
    m = Qwen3TTS(cfg_tts(tmp_path, referencia_habla=ref))
    assert m.verificar() == [] and "x-vector" in m.avisos()[0]


def test_falta_referencia_y_venv(tmp_path):
    m = Qwen3TTS(cfg_tts(tmp_path, qwen_python=str(tmp_path / "no" / "python")))
    problemas = m.verificar()
    assert any("instalar_qwen3tts" in p for p in problemas)
    assert any("VOZCLON_REFERENCIA_HABLA" in p for p in problemas)
    with pytest.raises(MotorNoDisponible):
        m.convertir(Peticion(Path("t.txt"), tmp_path / "o"))


def test_finetune_usa_hablante_y_checkpoint(tmp_path):
    ck = tmp_path / "output" / "checkpoint-epoch-2"; ck.mkdir(parents=True)
    m = Qwen3TTS(cfg_tts(tmp_path, tts_hablante="niko", tts_modelo=str(ck)))
    assert m.verificar() == [] and m.info()["modo"] == "fine-tune"
    argv, _ = m.comando(Peticion(tmp_path / "t.txt", tmp_path / "out"))
    assert argv[argv.index("--hablante") + 1] == "niko"
    assert argv[argv.index("--modelo") + 1] == str(ck)
    assert "--referencia" not in argv


def test_registros_separados(tmp_path):
    c = cfg_tts(tmp_path)
    assert isinstance(obtener_tts("qwen3tts", c), Qwen3TTS)
    with pytest.raises(ValueError):
        obtener_motor("qwen3tts", c)  # no es un motor de canto


def test_dividir_texto_por_frases():
    t = "Hola. Soy Nico, ingeniero físico. ¿Cómo estás? " + "palabra " * 80
    trozos = dividir_texto(t, max_chars=120)
    assert trozos[0] == "Hola. Soy Nico, ingeniero físico. ¿Cómo estás?"
    assert all(len(x) <= 120 for x in trozos)
    assert " ".join(trozos).split() == t.split()


def test_dividir_texto_vacio():
    assert dividir_texto("   \n ") == []


def _modulos_falsos(monkeypatch, llamadas):
    """torch y qwen_tts simulados con las firmas de qwen-tts 0.1.1."""
    import sys
    import types

    import numpy as np

    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float16, torch.float32 = "bf16", "fp16", "fp32"
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.manual_seed = lambda s: llamadas.append(("seed", s))

    class Modelo:
        @classmethod
        def from_pretrained(cls, nombre, **kw):
            llamadas.append(("from_pretrained", nombre, kw))
            return cls()

        def create_voice_clone_prompt(self, ref_audio, ref_text=None, x_vector_only_mode=False):
            llamadas.append(("prompt", ref_audio, ref_text, x_vector_only_mode))
            return ["prompt"]

        def generate_voice_clone(self, text, language=None, voice_clone_prompt=None, **kw):
            llamadas.append(("clone", text, language))
            return [np.full(2400, 0.1, np.float32)], 24000

        def generate_custom_voice(self, text, speaker, language=None, **kw):
            llamadas.append(("custom", text, speaker, language))
            return [np.full(2400, 0.1, np.float32)], 24000

    qwen = types.ModuleType("qwen_tts")
    qwen.Qwen3TTSModel = Modelo
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "qwen_tts", qwen)
    monkeypatch.setitem(sys.modules, "flash_attn", None)  # import falla → sdpa


def test_runner_zero_shot_concatena_trozos(tmp_path, monkeypatch):
    import soundfile as sf

    from vozclon.motores import qwen3tts_runner

    llamadas = []
    _modulos_falsos(monkeypatch, llamadas)
    txt, ref, reft = tmp_path / "t.txt", tmp_path / "ref.wav", tmp_path / "ref.txt"
    txt.write_text("Primera frase. Segunda frase.")
    reft.write_text("Hola, soy Nico.")
    out = tmp_path / "o" / "tts.wav"
    rc = qwen3tts_runner.main(["--texto-archivo", str(txt), "--salida", str(out), "--referencia", str(ref),
                               "--referencia-texto", str(reft), "--max-chars", "15", "--pausa", "0.1"])
    assert rc == 0
    pre = [c for c in llamadas if c[0] == "from_pretrained"][0]
    assert pre[2] == {"device_map": "cpu", "dtype": "fp32"}
    assert ("prompt", str(ref), "Hola, soy Nico.", False) in llamadas
    assert [c[1] for c in llamadas if c[0] == "clone"] == ["Primera frase.", "Segunda frase."]
    x, sr = sf.read(out)
    assert sr == 24000 and len(x) == 2400 * 2 + 2400  # dos trozos + 0.1 s de pausa


def test_runner_finetune(tmp_path, monkeypatch):
    from vozclon.motores import qwen3tts_runner

    llamadas = []
    _modulos_falsos(monkeypatch, llamadas)
    txt = tmp_path / "t.txt"; txt.write_text("Hola.")
    rc = qwen3tts_runner.main(["--texto-archivo", str(txt), "--salida", str(tmp_path / "a.wav"),
                               "--modelo", "ck", "--hablante", "niko"])
    assert rc == 0 and ("custom", "Hola.", "niko", "spanish") in llamadas


def test_runner_varias_frases_carga_el_modelo_una_vez(tmp_path, monkeypatch):
    """Issue #3: varias frases en una llamada = un from_pretrained y un prompt."""
    import soundfile as sf

    from vozclon.motores import qwen3tts_runner

    llamadas = []
    _modulos_falsos(monkeypatch, llamadas)
    ref, reft = tmp_path / "ref.wav", tmp_path / "ref.txt"
    reft.write_text("Hola, soy Nico.")
    argv = ["--referencia", str(ref), "--referencia-texto", str(reft)]
    for i, frase in enumerate(["Uno.", "Dos.", "Tres."], 1):
        t = tmp_path / f"t{i}.txt"; t.write_text(frase)
        argv += ["--texto-archivo", str(t), "--salida", str(tmp_path / "o" / f"{i}.wav")]
    assert qwen3tts_runner.main(argv) == 0
    assert sum(c[0] == "from_pretrained" for c in llamadas) == 1
    assert sum(c[0] == "prompt" for c in llamadas) == 1
    assert [c[1] for c in llamadas if c[0] == "clone"] == ["Uno.", "Dos.", "Tres."]
    for i in (1, 2, 3):
        x, sr = sf.read(tmp_path / "o" / f"{i}.wav")
        assert sr == 24000 and len(x) == 2400


def test_runner_salidas_no_calzan(tmp_path, monkeypatch):
    from vozclon.motores import qwen3tts_runner

    _modulos_falsos(monkeypatch, [])
    t = tmp_path / "t.txt"; t.write_text("Hola.")
    rc = qwen3tts_runner.main(["--texto-archivo", str(t), "--texto-archivo", str(t),
                               "--salida", str(tmp_path / "a.wav"), "--referencia", "r.wav"])
    assert rc == 2


def test_comando_con_varias_frases(tmp_path):
    ref = tmp_path / "ref.wav"; ref.touch()
    m = Qwen3TTS(cfg_tts(tmp_path, referencia_habla=ref))
    textos = [tmp_path / "a.txt", tmp_path / "b.txt"]
    p = Peticion(textos[0], tmp_path / "out", extra={"textos": textos})
    argv, _ = m.comando(p)
    pares = [(argv[i + 1], argv[i + 3]) for i, x in enumerate(argv) if x == "--texto-archivo"]
    assert pares == [(str(textos[0]), str(tmp_path / "out" / "tts_01.wav")),
                     (str(textos[1]), str(tmp_path / "out" / "tts_02.wav"))]
    assert m.salidas(p) == [tmp_path / "out" / "tts_01.wav", tmp_path / "out" / "tts_02.wav"]
    # una sola frase: mismo comando de siempre
    argv1, _ = m.comando(Peticion(textos[0], tmp_path / "out"))
    assert argv1.count("--texto-archivo") == 1 and argv1[argv1.index("--salida") + 1].endswith("tts.wav")
