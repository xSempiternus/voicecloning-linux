import numpy as np
import pytest

from conftest import SR, glissando, seno
from vozclon import tono


@pytest.mark.parametrize("f", [82.4, 130.8, 261.6, 523.3, 880.0])
def test_yin_mide_frecuencia(f):
    f0 = tono.f0_yin(seno(f), SR)
    assert np.median(f0[f0 > 0]) == pytest.approx(f, rel=0.01)
    assert (f0 > 0).mean() > 0.9


def test_silencio_sin_tono():
    assert (tono.f0_yin(np.zeros(SR, np.float32), SR) == 0).all()
    assert tono.rango(np.zeros(100)) is None


def test_rango_de_glissando():
    r = tono.rango(tono.f0_yin(glissando(110, 440), SR))
    assert 105 < r.p05 < 135 and 360 < r.p95 < 445
    assert r.a_dict()["mediana_nota"] in ("A3", "G#3", "A#3")


def test_nota():
    assert tono.hz_a_nota(440) == "A4"
    assert tono.hz_a_nota(261.63) == "C4"


def test_transposicion_con_instrumental_solo_octavas():
    cancion = tono.Rango(300, 400, 520, 80)   # melodía aguda
    voz = tono.Rango(150, 200, 260, 80)       # una octava abajo
    t = tono.sugerir_transposicion(cancion, voz, con_instrumental=True)
    assert t.semitonos == -12 and t.semitonos % 12 == 0
    assert t.cobertura_pct == pytest.approx(100, abs=1)


def test_transposicion_acapella_exacta():
    cancion = tono.Rango(220, 300, 400, 80)
    voz = tono.Rango(200, 250, 330, 80)
    t = tono.sugerir_transposicion(cancion, voz, con_instrumental=False)
    assert t.semitonos == round(12 * np.log2(250 / 300))  # -3


def test_aviso_si_no_cubre_rango():
    cancion = tono.Rango(150, 400, 900, 80)   # 2.5 octavas
    voz = tono.Rango(180, 220, 280, 80)       # rango de habla estrecho
    t = tono.sugerir_transposicion(cancion, voz)
    assert t.cobertura_pct < 70 and "rango" in t.motivo
