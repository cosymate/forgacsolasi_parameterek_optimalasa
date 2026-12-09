"""B2 – a mérési pontok log-térbeli konvex burka: jelzés (minden optimumnál, referenciánál) és korlát
(Coldingnál alapból, Taylornál Feladat(burok=True)-val)."""
import warnings

import numpy as np
import pytest

from forgacs_opt import Adatbazis, Feladat, Gep, optimalizal, referencia
from forgacs_opt.folyamat import BUROKON_KIVUL, burkon_belul
from forgacs_opt.modellek import Burok

GEP_TG = Gep(P_max=25, eta=0.8, n_min=50, n_max=4000, f_min=0.05, f_max=0.6, M_max=200)
E01 = Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=6.3)


@pytest.fixture(scope="module")
def db():
    warnings.simplefilter("ignore")
    return Adatbazis("adat/adatbazis_kitoltve.xlsx")


def test_burok_alapok():
    # négyzet a log-térben: 1..e mindkét tengelyen
    e = np.e
    b = Burok.pontokbol(x=[1, e, 1, e], y=[1, 1, e, e])
    assert b.tavolsag(x=np.sqrt(e), y=np.sqrt(e)) == pytest.approx(-0.5)        # középpont: 0,5 log-egység a laptól
    assert b.tavolsag(x=e ** 1.5, y=np.sqrt(e)) == pytest.approx(0.5)            # kívül, folytonos távolság
    assert b.tavolsag(x=np.array([1.0, e]), y=1.0).shape == (2,)                 # vektorizált (broadcast)
    # állandó tengely: a burok alacsonyabb dimenziós, a tengelytől mért távolság is számít
    b2 = Burok.pontokbol(x=[1, e, 1, e], y=[1, 1, e, e], z=[2, 2, 2, 2])
    assert b2.valtozo == ("x", "y") and b2.tavolsag(x=np.sqrt(e), y=np.sqrt(e), z=2.0) <= 0
    assert b2.tavolsag(x=np.sqrt(e), y=np.sqrt(e), z=2.0 * e) == pytest.approx(1.0)


def test_meresi_pontok_a_burkon_belul(db):
    k = db.kiserletek("P04")
    for mid in ("M03", "M20"):
        d = db.szerszam(mid).eltartam.burok_tavolsag(k["vc_m_min"].to_numpy(), k["f_mm_ford"].to_numpy(),
                                                       k["ap_mm"].to_numpy())
        assert np.all(d <= 1e-9) and np.isclose(d.max(), 0.0, atol=1e-9)      # a csúcspontok a burok felületén
    # a burok a doboz kis része (claude.ai-mérés: ~11%)
    t, elt = db.szerszam("M03").eltartam.tartomany, db.szerszam("M03").eltartam
    rng = np.random.default_rng(0)
    minta = [np.exp(rng.uniform(np.log(a), np.log(b), 100000)) for a, b in
             ((t.vc_min, t.vc_max), (t.f_min, t.f_max), (t.ap_min, t.ap_max))]
    assert 0.09 < np.mean(elt.burok_tavolsag(*minta) <= 0) < 0.13


def test_taylor_burok_csak_jelzes_alapbol(db):
    sz = db.szerszam("M03")
    e = optimalizal(E01, sz, GEP_TG, db.gazdasagi_alap(), cel="t_d")
    assert e["vc"] == pytest.approx(376.3, rel=2e-3)                              # a doboz-optimum változatlan
    assert e["burkon_belul"] is False and BUROKON_KIVUL in e["tartomany_hataran"] and not e["burok_korlat"]
    k = optimalizal(E01, sz, GEP_TG, db.gazdasagi_alap(), cel="K")
    assert k["burkon_belul"] is True and BUROKON_KIVUL not in k["tartomany_hataran"]


def test_taylor_burok_korlattal(db):
    """Robusztussági ellenőrzés (claude.ai, 2026-10-04): E01 t_d-optimum burokkal vc ≈ 329, T ≈ 8,0, t_d ≈ 2,477."""
    gazd = db.gazdasagi_alap()
    sz = db.szerszam("M03")
    fe = Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=6.3, burok=True)
    racs = optimalizal(fe, sz, GEP_TG, gazd, cel="t_d")
    assert racs["burkon_belul"] and "burok" in racs["aktiv_korlatok"]
    assert racs["vc"] == pytest.approx(329, rel=0.01) and racs["T"] == pytest.approx(8.0, rel=0.02)
    assert racs["t_d"] == pytest.approx(2.477, rel=5e-4)
    from forgacs_opt import GABeallitas
    ga = optimalizal(fe, sz, GEP_TG, gazd, cel="t_d", modszer="ga", beallitas=GABeallitas(seed=3))
    assert ga["burkon_belul"] and ga["t_d"] == pytest.approx(racs["t_d"], rel=1e-3)
    # log-margóval a megengedett tartomány bővül → legfeljebb ugyanolyan jó
    margo = optimalizal(Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=6.3, burok=True, burok_margo=0.1), sz, GEP_TG, gazd,
                        cel="t_d")
    assert margo["t_d"] <= racs["t_d"] + 1e-9


def test_colding_burok_a_keresesi_ter(db):
    gazd = db.gazdasagi_alap()
    sz = db.szerszam("M20")
    for cel in ("K", "t_d"):
        e = optimalizal(E01, sz, GEP_TG, gazd, cel=cel)
        assert e["burok_korlat"] and e["burkon_belul"]
    # kikapcsolva a t_d-optimum kilép a burokból (doboz)
    ki = optimalizal(Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=6.3, burok=False), sz, GEP_TG, gazd, cel="t_d")
    assert ki["burkon_belul"] is False


def test_toolguide_pont_burkon_kivul(db):
    """A ToolGuide E01-B pontja (vc 236, f 0,30, ap 1,25; he ≈ 0,202) mindkét modellnél a burkon kívül esik."""
    fe = Feladat(D=80.0, L=200.0, ap=1.25, Ra_max=6.3, tartomanyon_belul=False)
    for mid in ("M03", "M20"):
        assert burkon_belul(236.0, 0.30, fe, db.szerszam(mid)) is False
    r = referencia._pont("ToolGuide E01-B", 236.0, 0.30, fe, db.szerszam("M03"), GEP_TG, db.gazdasagi_alap(),
                         korrigal=False)
    assert r["burkon_belul"] is False
