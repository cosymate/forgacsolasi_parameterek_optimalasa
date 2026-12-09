"""Fogásfelosztás és többfogásos optimálás."""
import math
import warnings
from pathlib import Path

import pytest

from forgacs_opt import (Adatbazis, Feladat, GABeallitas, Szerszam, Tartomany, TaylorModell, TobbfogasosFeladat,
                         fogasterv, optimalizal, optimalizal_tobbfogas)
from test_genetikus import GEP

DB = Path(__file__).parents[1] / "adat" / "adatbazis_kitoltve.xlsx"


@pytest.fixture(scope="module")
def db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Adatbazis(str(DB))


def test_fogasterv_szamtan():
    sz = Szerszam(eltartam=TaylorModell(Cv=300, m=0.25, tartomany=Tartomany(ap_min=0.4, ap_max=2.0)))
    t = fogasterv(TobbfogasosFeladat(D0=60, Dv=50, L=100, ap_simito=0.5), sz)
    # Δ = 5;  n = ⌈4,5 / 2⌉ = 3;  ap,r = 1,5
    assert (t.n_nagyolo, t.ap_nagyolo, t.ap_simito) == (3, pytest.approx(1.5), 0.5)
    assert t.D_nagyolo == pytest.approx([60, 57, 54]) and t.D_simito == pytest.approx(51)
    assert t.D_simito - 2 * t.ap_simito == pytest.approx(50)
    assert not t.figyelmeztetesek


def test_simito_fogasmelyseg_a_tartomanyba_igazitva(db):
    t = fogasterv(TobbfogasosFeladat(D0=90, Dv=76, L=200), db.szerszam("M03"))
    assert t.ap_simito == 1.5 and t.figyelmeztetesek


def test_csak_simito_fogas_egyezik_az_egyfogasos_optimummal(db):
    sz, gazd = db.szerszam("M04"), db.gazdasagi_alap()
    tobb = optimalizal_tobbfogas(TobbfogasosFeladat(D0=61, Dv=60, L=150, Ra_max=3.2), sz, GEP, gazd, modszer="racs")
    egy = optimalizal(Feladat(D=61, L=150, ap=0.5, Ra_max=3.2), sz, GEP, gazd)
    assert tobb["fogasterv"].n_nagyolo == 0
    assert tobb["K"] == pytest.approx(egy["K"], rel=1e-12)


@pytest.mark.parametrize("mid, feladat", [
    ("M04", TobbfogasosFeladat(D0=60, Dv=54, L=150, Ra_max=3.2)),
    ("M03", TobbfogasosFeladat(D0=90, Dv=76, L=200, Ra_max=6.3)),     # nagyolás teljesítménykorlátos
])
@pytest.mark.parametrize("cel", ["K", "t_d"])
def test_ga_4_valtozo_eleri_a_szakaszonkenti_racsot(db, mid, feladat, cel):
    sz, gazd = db.szerszam(mid), db.gazdasagi_alap()
    racs = optimalizal_tobbfogas(feladat, sz, GEP, gazd, cel=cel, modszer="racs")
    for seed in range(3):
        ga = optimalizal_tobbfogas(feladat, sz, GEP, gazd, cel=cel, modszer="ga", beallitas=GABeallitas(seed=seed))
        assert ga[cel] == pytest.approx(racs[cel], rel=1e-3)
        assert ga["kiertekelesek"] < racs["kiertekelesek"] / 50


def test_osszegzes_es_fogasonkenti_atmero(db):
    sz, gazd = db.szerszam("M03"), db.gazdasagi_alap()
    e = optimalizal_tobbfogas(TobbfogasosFeladat(D0=90, Dv=76, L=200, Ra_max=6.3), sz, GEP, gazd, modszer="racs")
    # a fogásonkénti darabköltségek (mindegyik tartalmazza a mellékidőt) összege = az összesített költség
    K_ossz = sum(p["K"] - gazd.K_M * gazd.t_mell for p in e["fogasok"]) + gazd.K_M * gazd.t_mell
    assert e["K"] == pytest.approx(K_ossz, rel=1e-12)
    # állandó vágósebesség: a fordulatszám fogásonként az aktuális átmérőhöz igazodik
    for p in e["fogasok"]:
        assert p["n"] == pytest.approx(1000 * p["vc"] / (math.pi * p["D"]))
    assert [p["tipus"] for p in e["fogasok"]] == ["nagyoló", "nagyoló", "simító"]
    # az érdességkorlát csak a simító fogásra vonatkozik
    assert "Ra" not in e["fogasok"][0]["kihasznaltsag"] and "Ra" in e["fogasok"][-1]["kihasznaltsag"]


def test_nagyolo_tartomany_alatt_egyetlen_fogas_valasztva(db):
    # M03: ap 1,5–3,5 mm; Δ = 2,5, ap,f = 1,5 → a maradék 1,0 mm-es nagyoló fogás a tartomány alatt lenne,
    # a teljes ráhagyás viszont egy fogással leválasztható → az egyetlen fogást kell választani
    feladat = TobbfogasosFeladat(D0=80, Dv=75, L=200, Ra_max=6.3)
    assert any("ap_min" in s for s in fogasterv(feladat, db.szerszam("M03")).figyelmeztetesek)
    e = optimalizal_tobbfogas(feladat, db.szerszam("M03"), GEP, db.gazdasagi_alap(), modszer="racs")
    assert e["fogasterv"].n_nagyolo == 0 and e["fogasterv"].ap_simito == pytest.approx(2.5)
    assert not e["figyelmeztetesek"]
    assert [a["valasztott"] for a in e["alternativak"]] == [False, True]
    assert e["alternativak"][0]["K"] is None


def test_jobbik_fogasterv_valasztasa(db):
    # Δ = 3: egy fogás (3 mm) és 1,5 mm nagyoló + 1,5 mm simító is megengedett – a kisebb célfüggvényű nyer
    feladat = TobbfogasosFeladat(D0=80, Dv=74, L=200, Ra_max=6.3)
    sz, gazd = db.szerszam("M03"), db.gazdasagi_alap()
    for cel in ("K", "t_d"):
        e = optimalizal_tobbfogas(feladat, sz, GEP, gazd, cel=cel, modszer="racs")
        ertekek = [a[cel] for a in e["alternativak"]]
        assert None not in ertekek and e[cel] == pytest.approx(min(ertekek))


def test_tul_kis_raahagyas_nincs_megoldas(db):
    feladat = TobbfogasosFeladat(D0=80, Dv=78, L=200, Ra_max=6.3)     # Δ = 1 mm < ap_min = 1,5 mm
    assert optimalizal_tobbfogas(feladat, db.szerszam("M03"), GEP, db.gazdasagi_alap(), modszer="racs") is None
