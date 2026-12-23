from pathlib import Path

import pytest

from vozclon.config import Config
from vozclon.motores import Applio, MotorNoDisponible, Peticion, SeedVC, obtener_motor


def cfg_con(tmp_path, **kw):
    c = Config(datos=tmp_path / "datos", seedvc_dir=tmp_path / "seed-vc", applio_dir=tmp_path / "Applio")
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_seedvc_comando_de_canto(tmp_path):
    ref = tmp_path / "ref.wav"; ref.touch()
    m = SeedVC(cfg_con(tmp_path, referencia=ref))
    argv, cwd = m.comando(Peticion(Path("/x/voz.wav"), tmp_path / "out", semitonos=-12))
    s = " ".join(argv)
    assert "--f0-condition True" in s and "--semi-tone-shift -12" in s
    assert "--auto-f0-adjust False" in s and "--diffusion-steps 40" in s
    assert cwd == tmp_path / "seed-vc"


def test_seedvc_reporta_lo_que_falta(tmp_path):
    m = SeedVC(cfg_con(tmp_path))
    problemas = m.verificar()
    assert any("inference.py" in p for p in problemas)
    assert any("VOZCLON_REFERENCIA" in p for p in problemas)
    with pytest.raises(MotorNoDisponible):
        m.convertir(Peticion(Path("v.wav"), tmp_path / "o"))


def test_applio_comando(tmp_path):
    pth, idx = tmp_path / "niko.pth", tmp_path / "niko.index"
    pth.touch(); idx.touch()
    (tmp_path / "Applio").mkdir(); (tmp_path / "Applio" / "core.py").touch()
    m = Applio(cfg_con(tmp_path, modelo_pth=pth, modelo_index=idx))
    assert m.verificar() == []
    argv, _ = m.comando(Peticion(Path("/x/voz.wav"), tmp_path / "out", semitonos=12))
    assert argv[1:3] == ["core.py", "infer"]
    assert argv[argv.index("--pitch") + 1] == "12"
    assert argv[argv.index("--f0-method") + 1] == "rmvpe"


def test_motor_desconocido(tmp_path):
    with pytest.raises(ValueError):
        obtener_motor("sovits", cfg_con(tmp_path))
