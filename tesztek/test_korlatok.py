"""Gyakorlati korlátok: legkisebb/legnagyobb éltartam, karcsúság (L/D), előtolási sebesség (v_f = f·n)."""
import warnings
from pathlib import Path

import pytest

from forgacs_opt import Adatbazis, Feladat, Gep, TobbfogasosFeladat, optimalizal, optimalizal_tobbfogas
from forgacs_opt.futtatas import futtat
from test_genetikus import GEP

DB = str(Path(__file__).parents[1] / "adat" / "adatbazis_kitoltve.xlsx")


@pytest.fixture(scope="module")
def db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Adatbazis(DB)


def test_legkisebb_eltartam(db):
    sz, gazd = db.szerszam("M04"), db.gazdasagi_alap()
    alap = optimalizal(Feladat(D=60, L=150, ap=1.0, Ra_max=3.2), sz, GEP, gazd, cel="t_d")
    assert alap["T"] < 2                                    # az időoptimum nagyon rövid éltartamot ad
    e = optimalizal(Feladat(D=60, L=150, ap=1.0, Ra_max=3.2, T_min=15), sz, GEP, gazd, cel="t_d")
    assert e["T"] >= 15 * (1 - 1e-6) and "T_min" in e["aktiv_korlatok"]
    assert e["t_d"] > alap["t_d"]


def test_szuk_eltartam_savban_a_ket_optimum_kozel_esik(db):
    """Keskeny T-sávban K és t_d is (közel) a főidő monoton függvénye → az optimumuk (közel) ugyanaz a pont.
    (Pontos egyenlőséget – T_min = T_max – rács vagy GA nem talál el; arra a referencia.rogzitett_eltartam való.)"""
    sz, gazd = db.szerszam("M03"), db.gazdasagi_alap()
    fe = Feladat(D=80, L=200, ap=2.5, Ra_max=6.3, T_min=19.5, T_max=20.5)
    k, t = (optimalizal(fe, sz, GEP, gazd, cel=c) for c in ("K", "t_d"))
    assert 19.5 * (1 - 1e-6) <= k["T"] <= 20.5 * (1 + 1e-6) and 19.5 * (1 - 1e-6) <= t["T"] <= 20.5 * (1 + 1e-6)
    assert k["t_L"] == pytest.approx(t["t_L"], rel=2e-2)


def test_rogzitett_eltartam_pontosan(db):
    from forgacs_opt import referencia
    sz, gazd = db.szerszam("M03"), db.gazdasagi_alap()
    gep = Gep(P_max=25, eta=0.8, n_min=50, n_max=4000, f_min=0.05, f_max=0.6, M_max=200)   # a ToolGuide-gép
    fe = Feladat(D=80, L=200, ap=2.5, Ra_max=6.3)
    k = referencia.rogzitett_eltartam(fe, sz, gep, gazd, T=20, cel="K")
    t = referencia.rogzitett_eltartam(fe, sz, gep, gazd, T=20, cel="t_d")
    assert k["T"] == pytest.approx(20, rel=1e-9) and k["megengedett"]
    assert (k["vc"], k["f"]) == pytest.approx((t["vc"], t["f"]), rel=1e-9)      # a két optimum egybeesik
    assert k["K"] == pytest.approx(362.4, abs=0.1) and k["t_d"] == pytest.approx(2.546, abs=1e-3)   # CLAUDE.md
    # rögzített T mellett a szabad optimum nem lehet rosszabb
    assert optimalizal(fe, sz, gep, gazd, cel="K")["K"] <= k["K"] * (1 + 1e-6)
    # 7,5 kW-on T = 20 min-hez túl nagy vc kellene → nincs megengedett pont
    assert referencia.rogzitett_eltartam(fe, sz, GEP, gazd, T=20) is None


def test_karcsusag(db):
    sz, gazd = db.szerszam("M03"), db.gazdasagi_alap()
    karcsu = Feladat(D=40, L=200, ap=2.5, Ra_max=6.3, LD_max=3)        # L/D = 200/35 = 5,7
    assert optimalizal(karcsu, sz, GEP, gazd) is None
    r = futtat(db, "M03", karcsu, GEP, gazd, modszer="racs")
    assert any(s.startswith("Karcsú munkadarab") for s in r["figyelmeztetesek"])
    # a többfogásos feladatnál az utolsó fogás után a kész átmérő számít
    assert optimalizal_tobbfogas(TobbfogasosFeladat(D0=90, Dv=76, L=200, Ra_max=6.3, LD_max=3),
                                 sz, GEP, gazd, modszer="racs") is not None          # 200/76 = 2,6
    assert optimalizal_tobbfogas(TobbfogasosFeladat(D0=90, Dv=76, L=240, Ra_max=6.3, LD_max=3),
                                 sz, GEP, gazd, modszer="racs") is None              # 240/76 = 3,2


def test_eloltolasi_sebesseg(db):
    sz, gazd = db.szerszam("M01"), db.gazdasagi_alap()
    gep = Gep(P_max=7.5, eta=0.8, n_min=50, n_max=3000, f_min=0.05, f_max=0.6, vf_max=250.0)
    e = optimalizal(Feladat(D=60, L=150, ap=1.5, Ra_max=3.2), sz, gep, gazd, cel="t_d")
    assert e["f"] * e["n"] <= 250.0 * (1 + 1e-9) and "vf_max" in e["aktiv_korlatok"]
