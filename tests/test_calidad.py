"""La métrica distingue una voz (armónicos + formantes) de un pitido."""

import numpy as np
import pytest

from vozclon import audio, calidad

SR = 16000
RNG = np.random.default_rng(0)


def voz(f0=120.0, seg=3.0, formantes=(700, 1200, 2600), ruido=0.01):
    """Voz sintética: armónicos con envolvente de formantes, vibrato y deriva de tono."""
    t = np.arange(int(seg * SR)) / SR
    f = f0 * (1 + 0.03 * np.sin(2 * np.pi * 5 * t)) * (1 + 0.15 * np.sin(2 * np.pi * 0.4 * t))
    fase = 2 * np.pi * np.cumsum(f) / SR
    x = np.zeros_like(t)
    for h in range(1, 40):
        fh = h * f0
        if fh > 7500:
            break
        g = sum(np.exp(-((fh - F) / 150) ** 2) for F in formantes) + 0.05 / h
        x += g * np.sin(h * fase)
    x *= 0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 2.5 * t))
    x = x / np.max(np.abs(x)) * 0.5
    return (x + ruido * RNG.standard_normal(len(x))).astype(np.float32)


def seno(f, seg=3.0, amp=0.4):
    t = np.arange(int(seg * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


@pytest.mark.parametrize("x", [voz(), voz(110, formantes=(300, 800, 2300)), voz(220)])
def test_voz_limpia_sin_pitidos(x):
    assert calidad.tono_puro(x, SR)[1] == 0.0
    assert calidad.zumbidos(x, SR) == []


def test_tono_puro_es_pitido():
    seg, pct = calidad.tono_puro(seno(200), SR)
    assert pct > 95 and seg > 2.5


def test_sintoma_v1_tono_con_voz_de_fondo():
    """La v1: un tono que sigue la melodía con la voz apenas audible detrás."""
    assert calidad.tono_puro(seno(150) + 0.15 * voz(), SR)[1] > 90


def test_pitido_parcial_se_mide_en_proporcion():
    x = voz()
    x[: SR] = seno(180, 1.0)  # el primer segundo es pitido
    pct = calidad.tono_puro(x, SR)[1]
    assert 25 < pct < 45


def test_zumbido_agudo_sobre_voz():
    z = calidad.zumbidos(voz() + seno(6000, amp=0.02), SR)
    assert len(z) == 1 and abs(z[0] - 6000) < 20


def test_ruido_no_es_pitido():
    x = (0.1 * RNG.standard_normal(3 * SR)).astype(np.float32)
    assert calidad.tono_puro(x, SR)[1] == 0.0 and calidad.zumbidos(x, SR) == []


def test_recorte():
    x = np.clip(voz() * 4, -1, 1)
    assert calidad.recorte(x) > 1.0
    assert calidad.recorte(voz()) == 0.0


def test_evaluar_y_comparar_ordenan(tmp_path):
    limpio = audio.guardar(tmp_path / "qwen.wav", voz(), SR)
    malo = audio.guardar(tmp_path / "sovits.wav", seno(150) + 0.15 * voz(), SR)
    ref = audio.guardar(tmp_path / "ref.wav", voz(125), SR)

    def emb_falso(x, sr):  # embedding = energía por bandas, suficiente para la prueba
        e = np.abs(np.fft.rfft(x[: sr]))[: 4000]
        return e.reshape(40, 100).mean(axis=1)

    r = calidad.comparar([malo, limpio], ref, emb_falso)
    assert [c["archivo"].endswith(n) for c, n in zip(r, ("qwen.wav", "sovits.wav"))] == [True, True]
    assert r[0]["veredicto"] == "limpio" and r[1]["veredicto"] == "con problemas"
    assert r[0]["similitud"] is not None


def test_sin_resemblyzer_no_inventa_similitud(tmp_path):
    a = audio.guardar(tmp_path / "a.wav", voz(), SR)
    c = calidad.evaluar(a, referencia=a, embebedor=None)
    assert c.similitud is None and "resemblyzer" in c.similitud_nota


def test_resemblyzer_carga_sus_pesos_con_pytorch_nuevo(tmp_path, monkeypatch):
    """PyTorch >= 2.6: weights_only=False solo para el pretrained.pt de Resemblyzer (issue #3)."""
    import sys
    import types

    from vozclon import calidad

    llamadas = []

    def load_original(f, *args, **kw):
        llamadas.append((str(f), kw.get("weights_only", True)))
        return {"model_state": {}}

    torch = types.ModuleType("torch")
    torch.load = load_original
    paquete = tmp_path / "resemblyzer"
    paquete.mkdir()
    (paquete / "pretrained.pt").touch()
    rz = types.ModuleType("resemblyzer")
    rz.__file__ = str(paquete / "__init__.py")

    class VoiceEncoder:
        def __init__(self, verbose=True):
            torch.load(paquete / "pretrained.pt", map_location="cpu")  # como hace Resemblyzer
            torch.load(tmp_path / "otro.pt")                             # cualquier otro archivo

        def embed_utterance(self, x):
            return np.ones(3)

    rz.VoiceEncoder = VoiceEncoder
    rz.preprocess_wav = lambda x, source_sr=None: x
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "resemblyzer", rz)

    emb = calidad.embebedor_resemblyzer()
    assert emb is not None and emb(np.zeros(10), 16000).shape == (3,)
    assert llamadas == [(str(paquete / "pretrained.pt"), False), (str(tmp_path / "otro.pt"), True)]
    assert torch.load is load_original  # se restaura
