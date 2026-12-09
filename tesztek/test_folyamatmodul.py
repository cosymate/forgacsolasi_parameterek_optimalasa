"""A folyamatmodul (MUNKACSOMAG A1): interfész, a közös réteggel azonos eredmény, Woxén-féle he."""
import warnings
from pathlib import Path

import numpy as np
import pytest

from forgacs_opt import Adatbazis, Feladat
from forgacs_opt.folyamat import ertekel, keresesi_hatarok
from forgacs_opt.folyamatmodul import ALAPERTELMEZETT, Folyamatmodul, KulsoHosszesztergalas
from test_genetikus import GEP

DB = str(Path(__file__).parents[1] / "adat" / "adatbazis_kitoltve.xlsx")


@pytest.fixture(scope="module")
def db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Adatbazis(DB)


def test_interfesz():
    modul = KulsoHosszesztergalas()
    for nev in ("valtozok", "keresesi_hatarok", "foido", "jellemzok", "korlatok"):
        assert callable(getattr(modul, nev)), nev
    assert [v.nev for v in modul.valtozok()] == ["vc", "f"]
    assert isinstance(ALAPERTELMEZETT, KulsoHosszesztergalas)
    _: Folyamatmodul = modul    # típusellenőrzésnél: a Protocolnak megfelel


def test_a_kozos_reteg_a_modulra_tamaszkodik(db):
    fe, sz, gazd = Feladat(D=80, L=200, ap=2.5, Ra_max=6.3), db.szerszam("M03"), db.gazdasagi_alap()
    assert keresesi_hatarok(fe, sz, GEP) == ALAPERTELMEZETT.keresesi_hatarok(fe, sz, GEP)
    e = ertekel(200.0, 0.3, fe, sz, GEP, gazd, folyamat=KulsoHosszesztergalas())
    assert float(e["t_L"]) == pytest.approx(np.pi * 80 * 200 / (1000 * 200 * 0.3), rel=1e-15)
    assert set(e["kihasznaltsag"]) >= {"n_max", "n_min", "f_max", "f_min", "teljesitmeny", "Ra"}


@pytest.mark.parametrize("f, ap, kappa, vart", [
    (0.4016, 2.5, 95, 0.317),    # az M03 költségoptimuma (CLAUDE.md: 0,317 mm)
    (0.311, 1.25, 75, 0.206),    # ToolGuide E01-B, DCBNR (κr 75°): 0,206 mm
    (0.311, 1.25, 95, 0.209),    # ugyanez 95°-kal: 0,209 mm
])
def test_woxen_he(f, ap, kappa, vart):
    assert ALAPERTELMEZETT.ekvivalens_forgacsvastagsag(f, ap, 0.8, kappa) == pytest.approx(vart, abs=5e-4)
