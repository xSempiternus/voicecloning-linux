import json

import numpy as np

from conftest import SR, glissando, seno
from vozclon import audio
from vozclon.dataset import preparar


def test_preparar_dataset(tmp_path):
    entrada = tmp_path / "crudo"
    s = np.zeros(SR, np.float32)
    audio.guardar(entrada / "toma1.wav", np.concatenate([glissando(110, 440, 5), s, seno(200, 4)]), SR)
    audio.guardar(entrada / "toma2.wav", seno(150, 6, amp=0.05), 22050)
    (entrada / "nota.txt").write_text("no es audio")
    rep = preparar(entrada, tmp_path / "clips")
    assert rep["archivos"] == 2 and rep["clips"] == 3
    assert rep["minutos"] < 1 and any("min útiles" in a for a in rep["avisos"])
    clips = sorted((tmp_path / "clips").glob("*.wav"))
    assert len(clips) == 3
    for c in clips:
        x, sr = audio.cargar(c, sr=None)
        assert sr == SR and abs(audio.rms_db(x) + 20) < 0.5
    assert json.loads((tmp_path / "clips" / "reporte_dataset.json").read_text())["clips"] == 3
