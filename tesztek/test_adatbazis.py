import warnings
from pathlib import Path

import pytest

from forgacs_opt import Adatbazis, KienzleModell

DB = Path(__file__).parents[1] / "adat" / "adatbazis_kitoltve.xlsx"


def test_m04_teljes_szerszam():
    sz = Adatbazis(str(DB)).szerszam("M04")
    assert sz.ero is not None and sz.ra is not None
    assert 0.5 < sz.taylor.m < 0.6
    assert sz.taylor.tartomany.vc_min == 28


def test_osszefoglalo():
    o = Adatbazis(str(DB)).osszefoglalo()
    assert o.loc["M04", "teljes_Taylor"] and o.loc["M04", "Kienzle"]
    assert not o.loc["M06", "teljes_Taylor"]


def test_kienzle_katalogusbol_es_gazdasagi_alap():
    db = Adatbazis(str(DB))
    assert db.szerszam("M03").ero.kc11 == 1500
    g = db.gazdasagi_alap()
    assert 100 < g.K_M < 200 and 500 < g.K_S < 2000 and g.t_cs == 2.0


def test_katalogus_referencia():
    db = Adatbazis(str(DB))
    assert db.katalogus_referencia("M03") == (280, 0.35)
    assert db.katalogus_referencia("M04") == (None, None)


def test_homlokszog_korrekcio():
    alap = KienzleModell(kc11=2000, mc=0.2)
    korr = KienzleModell(kc11=2000, mc=0.2, gamma_deg=7, gamma_ref_deg=0)
    assert korr.ero(100, 0.3, 2) == pytest.approx(0.93 * alap.ero(100, 0.3, 2))


def test_katalogus_kienzle_gamma_korrigalt():
    db = Adatbazis(str(DB))
    for mid in ("M01", "M03"):
        assert db.szerszam(mid).ero.homlokszog_tenyezo == pytest.approx(0.93)


def test_m04_kienzle_kappa_95_forrasbol():
    """F06: PCLNR tartó, κr = 95°; a saját mérésből illesztett kc1.1-et nem kell γ-ra korrigálni."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ero = Adatbazis(str(DB)).szerszam("M04").ero
    assert ero.kappa_r_deg == 95 and ero.homlokszog_tenyezo == 1.0
    # az illesztett modell előrejelzése nem függhet a κr-feltevéstől (a korábbi 90°-os illesztéshez képest)
    regi = KienzleModell(kc11=2463.131313, mc=0.397246, kappa_r_deg=90)
    assert ero.ero(90, 0.25, 1.0) == pytest.approx(regi.ero(90, 0.25, 1.0), rel=1e-6)
