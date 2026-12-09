"""A genetikus algoritmus ellenőrzése: kézi példa (T1), zárt képlet (T2), rácskeresés, reprodukálhatóság."""
import warnings
from pathlib import Path

import numpy as np
import pytest

from forgacs_opt import (Adatbazis, Gep, Feladat, Szerszam, Gazdasagi, GABeallitas, optimalizal)
from forgacs_opt.genetikus import deb_sorrend
from test_sztaki import SZERSZAM as SZTAKI_SZERSZAM, GEP as SZTAKI_GEP, GAZD as SZTAKI_GAZD
from test_crif import TAYLOR as CRIF_TAYLOR, T_E, T_P

DB = Path(__file__).parents[1] / "adat" / "adatbazis_kitoltve.xlsx"
GEP = Gep(P_max=7.5, eta=0.8, n_min=50, n_max=3000, f_min=0.05, f_max=0.6)
ESETEK = {"M04": Feladat(D=60.0, L=150.0, ap=1.0, Ra_max=3.2),
          "M03": Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=6.3),     # teljesítménykorlátos
          "M01": Feladat(D=60.0, L=150.0, ap=1.5, Ra_max=3.2)}


@pytest.fixture(scope="module")
def db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Adatbazis(str(DB))


def test_deb_sorrend():
    cel = np.array([5.0, 1.0, 3.0, 0.5])
    sertes = np.array([0.0, 0.2, 0.0, 0.1])
    # megengedettek (0, 2) célfüggvény szerint, utánuk a nem megengedettek sértés szerint (3, 1)
    assert list(deb_sorrend(cel, sertes)) == [2, 0, 3, 1]


@pytest.mark.parametrize("ap, n_vart", [(2.0, 377.0), (5.0, 319.62)])
def test_ga_sztaki_pelda(ap, n_vart):
    feladat = Feladat(D=250.0, L=100.0, ap=ap, tartomanyon_belul=False)
    e = optimalizal(feladat, SZTAKI_SZERSZAM, SZTAKI_GEP, SZTAKI_GAZD, cel="K", modszer="ga",
                    beallitas=GABeallitas(seed=1))
    assert e["f"] == pytest.approx(0.35, rel=2e-3)
    assert e["n"] == pytest.approx(n_vart, rel=1e-2)
    assert e["T"] == pytest.approx(26.0, rel=2e-2)


@pytest.mark.parametrize("cel, gazd, T_vart", [
    ("K", Gazdasagi(K_M=13, K_S=70, t_cs=0, t_mell=0), T_E),
    ("t_d", Gazdasagi(K_M=13, K_S=70, t_cs=2.0, t_mell=0), T_P)])
def test_ga_zart_kepletes_eltartam(cel, gazd, T_vart):
    gep = Gep(P_max=1e6, n_min=1, n_max=1e5, f_min=0.40, f_max=0.4001)
    e = optimalizal(Feladat(D=100.0, L=100.0, ap=2.0, tartomanyon_belul=False), Szerszam(eltartam=CRIF_TAYLOR),
                    gep, gazd, cel=cel, modszer="ga", beallitas=GABeallitas(seed=1))
    assert e["T"] == pytest.approx(T_vart, rel=1e-2)


@pytest.mark.parametrize("mid", list(ESETEK))
@pytest.mark.parametrize("cel", ["K", "t_d"])
def test_ga_eleri_a_racskereses_optimumat(db, mid, cel):
    szerszam, feladat, gazd = db.szerszam(mid), ESETEK[mid], db.gazdasagi_alap()
    racs = optimalizal(feladat, szerszam, GEP, gazd, cel=cel)
    for seed in range(5):
        ga = optimalizal(feladat, szerszam, GEP, gazd, cel=cel, modszer="ga", beallitas=GABeallitas(seed=seed))
        assert ga[cel] == pytest.approx(racs[cel], rel=5e-3)
        assert ga["kiertekelesek"] < racs["kiertekelesek"] / 20
        # ugyanabban a sarokban van; két aktív korlát csúcsát a GA csak ~1%-on belül közelíti meg
        assert all(ga["kihasznaltsag"][k] > 0.97 for k in racs["aktiv_korlatok"])


def test_ga_reprodukalhato(db):
    args = (ESETEK["M03"], db.szerszam("M03"), GEP, db.gazdasagi_alap())
    a = optimalizal(*args, modszer="ga", beallitas=GABeallitas(seed=7))
    b = optimalizal(*args, modszer="ga", beallitas=GABeallitas(seed=7))
    assert (a["vc"], a["f"]) == (b["vc"], b["f"])
    assert len(a["konvergencia"]["legjobb"]) == a["generaciok"] + 1


def test_nincs_megengedett_megoldas(db):
    feladat = Feladat(D=60.0, L=150.0, ap=3.0, Ra_max=3.2)       # ap > 1,33: az M04 tartományán kívül
    args = (feladat, db.szerszam("M04"), GEP, db.gazdasagi_alap())
    assert optimalizal(*args) is None
    assert optimalizal(*args, modszer="ga", beallitas=GABeallitas(seed=1, generaciok=30)) is None


def test_ismeretlen_modszer(db):
    with pytest.raises(ValueError):
        # (a „pso” 2026-10-05 óta érvényes módszer – B8)
        optimalizal(ESETEK["M03"], db.szerszam("M03"), GEP, db.gazdasagi_alap(), modszer="szimplex")
