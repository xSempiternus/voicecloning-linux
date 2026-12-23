import numpy as np

from conftest import SR, seno
from vozclon import audio


def test_mezcla_no_corta_y_no_satura():
    v, i = seno(220, 1.0, amp=0.9), seno(110, 2.0, amp=0.9)
    m = audio.mezclar(v, i)
    assert len(m) == len(i)
    assert np.max(np.abs(m)) <= 0.98 + 1e-6


def test_normalizar_rms_es_lineal():
    x = seno(220, 1.0, amp=0.1)
    y = audio.normalizar_rms(x, -20)
    assert abs(audio.rms_db(y) + 20) < 0.1
    # ganancia lineal: la forma de onda no cambia
    assert np.allclose(y / np.max(np.abs(y)), x / np.max(np.abs(x)), atol=1e-5)


def test_trozos_por_silencio():
    s = np.zeros(SR, np.float32)
    x = np.concatenate([seno(200, 4), s, seno(300, 5), s, seno(250, 1)])  # el último es corto
    trozos = audio.trozos_por_silencio(x, SR, min_s=3, max_s=15)
    assert len(trozos) == 2
    assert all(3 <= (b - a) / SR <= 15.1 for a, b in trozos)


def test_trozo_largo_se_parte():
    trozos = audio.trozos_por_silencio(seno(200, 40), SR, min_s=3, max_s=15)
    assert len(trozos) == 3


def test_guardar_y_cargar(tmp_path):
    p = audio.guardar(tmp_path / "a.wav", seno(220, 0.5, sr=22050), 22050)
    x, sr = audio.cargar(p)  # remuestrea a 44.1 kHz
    assert sr == 44100 and abs(len(x) - 22050) < 5
