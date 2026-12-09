"""B8 – megoldó-portfólió: választási szabály, egyezés-jelzés, alapértelmezés, determinizmus."""
import warnings

import pytest

from forgacs_opt import Adatbazis, Feladat, Gep, GABeallitas, TobbfogasosFeladat, optimalizal, optimalizal_tobbfogas
from forgacs_opt import portfolio
from forgacs_opt.futtatas import futtat
from forgacs_opt.portfolio import megold, valaszt

GEP_TG = Gep(P_max=25, eta=0.8, n_min=50, n_max=4000, f_min=0.05, f_max=0.6, M_max=200)
E01 = Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=6.3)


@pytest.fixture(scope="module")
def db():
    warnings.simplefilter("ignore")
    return Adatbazis("adat/adatbazis_kitoltve.xlsx")


def _e(K, n):
    return {"K": K, "t_d": 1.0, "kiertekelesek": n}


def test_valasztasi_szabaly():
    # kisebb érték nyer
    assert valaszt({"ga": _e(100.0, 10), "pso": _e(99.0, 50)}, "K") == "pso"
    # megengedett előbb (None = nincs megengedett megoldás)
    assert valaszt({"ga": None, "pso": _e(120.0, 50)}, "K") == "pso"
    assert valaszt({"ga": None, "pso": None}, "K") is None
    # döntetlen (≤ 0,01%): kevesebb kiértékelés; ha van egzakt az egyezők között, az
    assert valaszt({"ga": _e(100.0, 9000), "pso": _e(100.005, 6000)}, "K") == "pso"
    assert valaszt({"ga": _e(100.0, 9000), "pso": _e(100.0, 6000), "egzakt": _e(100.004, 200)}, "K") == "egzakt"
    # az egzakt sem nyer, ha érdemben rosszabb (nem fordulhat elő, de a szabály egyértelmű)
    assert valaszt({"ga": _e(100.0, 9000), "egzakt": _e(100.5, 200)}, "K") == "ga"


@pytest.mark.parametrize("ertekek, vart, ujra", [
    ((100.0, 100.005), "egyezik", False),
    ((100.0, 100.05), "kis eltérés", True),
    ((100.0, 101.0), "nem egyezik", True),
])
def test_egyezes_kuszobok(monkeypatch, ertekek, vart, ujra):
    hivasok = []

    def hamis(m, feladat, szerszam, gep, gazd, cel, seed):
        hivasok.append((m, seed))
        return {"K": ertekek[0] if m == "ga" else ertekek[1], "t_d": 1.0, "kiertekelesek": 100, "seed": seed}

    monkeypatch.setattr(portfolio, "futtat_egy", hamis)
    monkeypatch.setattr(portfolio, "log_konvex", lambda sz: False)
    p = megold(None, None, None, None, cel="K", megoldo="auto", seed=1)
    assert p["egyezes"] == vart and p["ujrafuttatva"] is ujra and p["ajanlott"] == "ga"
    if ujra:   # 3 további seed mindkét metaheurisztikával
        assert sorted(s for m, s in hivasok if m == "pso") == [1, 2, 3, 4]


def test_auto_taylor_egzakt_ajanlott(db):
    p = megold(E01, db.szerszam("M03"), GEP_TG, db.gazdasagi_alap(), cel="K", megoldo="auto")
    assert set(p["eredmenyek"]) == {"ga", "pso", "egzakt"}
    assert p["ajanlott"] == "egzakt" and p["egyezes"] == "egyezik"
    assert p["eredmenyek"]["egzakt"]["K"] == pytest.approx(optimalizal(E01, db.szerszam("M03"), GEP_TG,
                                                                       db.gazdasagi_alap())["K"], rel=1e-6)


def test_auto_colding_nincs_egzakt(db):
    p = megold(E01, db.szerszam("M20"), GEP_TG, db.gazdasagi_alap(), cel="t_d", megoldo="auto")
    assert set(p["eredmenyek"]) == {"ga", "pso"} and "egzakt" in p["nem_alkalmazhato"]
    assert p["ajanlott"] in ("ga", "pso") and p["egyezes"] == "egyezik"
    # explicit egzakt Colding-modellre: nincs eredmény, indoklással
    q = megold(E01, db.szerszam("M20"), GEP_TG, db.gazdasagi_alap(), megoldo="egzakt")
    assert q["ajanlott"] is None and "egzakt" in q["nem_alkalmazhato"]


def test_tobbfogas_portfolio(db):
    fe = TobbfogasosFeladat(D0=100.0, Dv=80.0, L=200.0, Ra_max=6.3, ap_simito=1.5)
    gazd = db.gazdasagi_alap()
    p = megold(fe, db.szerszam("M03"), GEP_TG, gazd, cel="K", megoldo="mind")
    assert set(p["eredmenyek"]) == {"ga", "pso", "egzakt", "racs"}
    ref = optimalizal_tobbfogas(fe, db.szerszam("M03"), GEP_TG, gazd, cel="K", modszer="racs")["K"]
    assert p["eredmenyek"]["egzakt"]["K"] == pytest.approx(ref, rel=1e-6)
    assert p["eredmenyek"]["egzakt"]["fogasterv"].leiras == p["eredmenyek"]["ga"]["fogasterv"].leiras


def test_seeddel_determinisztikus(db):
    gazd, sz = db.gazdasagi_alap(), db.szerszam("M20")
    for m in ("ga", "pso"):
        a = portfolio.futtat_egy(m, E01, sz, GEP_TG, gazd, "K", 7)
        b = portfolio.futtat_egy(m, E01, sz, GEP_TG, gazd, "K", 7)
        assert (a["vc"], a["f"], a["kiertekelesek"]) == (b["vc"], b["f"], b["kiertekelesek"])


def test_futtat_alapertelmezes_ga_valtozatlan(db):
    """A könyvtári alap ('ga') egyetlen GA-futás – ugyanaz, mint a közvetlen GA-hívás (az arany kimenet alapja)."""
    gazd = db.gazdasagi_alap()
    fe = TobbfogasosFeladat(D0=80.0, Dv=75.0, L=200.0, Ra_max=6.3)
    r = futtat(db, "M03", fe, GEP_TG, gazd)
    assert set(r["portfolio"]["K"]["eredmenyek"]) == {"ga"} and r["portfolio"]["K"]["egyezes"] is None
    kozvetlen = optimalizal_tobbfogas(fe, db.szerszam("M03"), GEP_TG, gazd, cel="K", modszer="ga",
                                      beallitas=GABeallitas(seed=1))
    assert r["eredmenyek"]["K"]["K"] == kozvetlen["K"]


def test_colding_ap_jelzes(db):
    elt = db.szerszam("M20").eltartam
    assert elt.ap_mert_min == pytest.approx(1.5)
    assert any("mért tartományon kívül" in s for s in elt.hataron(300.0, 0.3, 1.0))
    assert not any("mért tartományon kívül" in s for s in elt.hataron(300.0, 0.3, 2.0))
