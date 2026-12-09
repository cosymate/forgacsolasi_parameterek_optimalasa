"""B4 – log-konvex egzakt referencia, zárt alak, PSO és a közös normált feladat."""
import warnings
from dataclasses import replace

import numpy as np
import pytest

from forgacs_opt import Adatbazis, Feladat, Gep, optimalizal, optimalizal_tobbfogas
from forgacs_opt.egzakt import log_konvex, log_konvex_tobbfogas
from forgacs_opt.osszevetes import egyfogas_problema, fut_de, fut_ga, fut_pso, tobbfogas_problema

GEP_TG = Gep(P_max=25, eta=0.8, n_min=50, n_max=4000, f_min=0.05, f_max=0.6, M_max=200)
GEP_75 = Gep(P_max=7.5, eta=0.8, n_min=50, n_max=3000, f_min=0.05, f_max=0.6)
E01 = Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=6.3)


@pytest.fixture(scope="module")
def db():
    warnings.simplefilter("ignore")
    return Adatbazis("adat/adatbazis_kitoltve.xlsx")


@pytest.mark.parametrize("gep", [GEP_TG, GEP_75])
@pytest.mark.parametrize("cel", ["K", "t_d"])
def test_egzakt_egyezik_a_raccsal(db, gep, cel):
    gazd, sz = db.gazdasagi_alap(), db.szerszam("M03")
    x, r = log_konvex(E01, sz, gep, gazd, cel=cel), optimalizal(E01, sz, gep, gazd, cel=cel)
    assert x[cel] <= r[cel] * (1 + 1e-9)                 # az egzakt soha nem rosszabb a rácsnál
    assert x[cel] == pytest.approx(r[cel], rel=1e-6)


def test_egzakt_burokkal_es_elfajult_metszettel(db):
    gazd, sz = db.gazdasagi_alap(), db.szerszam("M03")
    fe = replace(E01, burok=True)
    assert log_konvex(fe, sz, GEP_TG, gazd, cel="t_d")["t_d"] == pytest.approx(
        optimalizal(fe, sz, GEP_TG, gazd, cel="t_d")["t_d"], rel=1e-6)
    # E02 burokkal, margó nélkül: a simító ap = 1,5 a mért ap-tartomány széle, ott a burok metszete egy szakasz –
    # a rács nem talál pontot, az egzakt megoldó igen (a simító pont a (405; 0,30) mérési pontra esik)
    from forgacs_opt import TobbfogasosFeladat
    e02 = TobbfogasosFeladat(D0=100.0, Dv=80.0, L=200.0, Ra_max=6.3, ap_simito=1.5, burok=True)
    assert optimalizal_tobbfogas(e02, sz, GEP_TG, gazd, modszer="racs") is None
    x = log_konvex_tobbfogas(e02, sz, GEP_TG, gazd)
    assert x["pontok"][-1] == pytest.approx((405.0, 0.30), rel=1e-6)
    assert all(p["burkon_belul"] for p in x["fogasok"])


def test_egzakt_tobbfogas(db):
    from forgacs_opt import TobbfogasosFeladat
    gazd, sz = db.gazdasagi_alap(), db.szerszam("M03")
    fe = TobbfogasosFeladat(D0=100.0, Dv=80.0, L=200.0, Ra_max=6.3, ap_simito=1.5)
    for cel in ("K", "t_d"):
        x = log_konvex_tobbfogas(fe, sz, GEP_TG, gazd, cel=cel)
        r = optimalizal_tobbfogas(fe, sz, GEP_TG, gazd, cel=cel, modszer="racs")
        assert x[cel] == pytest.approx(r[cel], rel=1e-6)


def test_egzakt_colding_nem_alkalmazhato(db):
    with pytest.raises(ValueError, match="posinom"):
        log_konvex(E01, db.szerszam("M20"), GEP_TG, db.gazdasagi_alap())


def test_zart_alak_korlat_nelkul(db):
    """Korlát nélkül (rögzített f) T = T_E = (1/m − 1)(t_cs + K_S/K_M), ill. T_P = (1/m − 1)·t_cs."""
    gazd, sz = db.gazdasagi_alap(), db.szerszam("M03")
    m = sz.eltartam.m
    gep = Gep(P_max=1e9, n_min=1, n_max=1e7, f_min=0.3, f_max=0.3)
    fe = Feladat(D=80.0, L=200.0, ap=2.5, tartomanyon_belul=False)
    assert log_konvex(fe, sz, gep, gazd, cel="K")["T"] == pytest.approx((1 / m - 1) * (gazd.t_cs + gazd.K_S / gazd.K_M),
                                                                         rel=1e-6)
    assert log_konvex(fe, sz, gep, gazd, cel="t_d")["T"] == pytest.approx((1 / m - 1) * gazd.t_cs, rel=1e-6)


@pytest.mark.parametrize("mid", ["M03", "M20"])
def test_metaheurisztikak_azonos_feladaton(db, mid):
    gazd, sz = db.gazdasagi_alap(), db.szerszam(mid)
    ref = optimalizal(E01, sz, GEP_TG, gazd, cel="K")["K"]
    p = egyfogas_problema(E01, sz, GEP_TG, gazd, "K")
    for fv in (fut_ga, fut_pso):
        assert fv(p, 0)["cel"] == pytest.approx(ref, rel=1e-4)
    assert fut_de(p, 0, tol=1e-8, maxiter=3000)["cel"] == pytest.approx(ref, rel=1e-4)
    # a többfogásos normált feladat a GA-éval azonos optimumot ad
    from forgacs_opt import TobbfogasosFeladat
    fe = TobbfogasosFeladat(D0=100.0, Dv=80.0, L=200.0, Ra_max=6.3, ap_simito=1.5)
    p4 = tobbfogas_problema(fe, sz, GEP_TG, gazd, "K")
    assert p4.n == 4
    assert fut_pso(p4, 0)["cel"] == pytest.approx(
        optimalizal_tobbfogas(fe, sz, GEP_TG, gazd, cel="K", modszer="racs")["K"], rel=1e-4)
