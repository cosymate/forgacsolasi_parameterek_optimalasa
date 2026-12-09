"""Érzékenységvizsgálat: változatok, tornádó, Taylor-illesztés, bootstrap."""
import warnings
from pathlib import Path

import pandas as pd
import pytest

from forgacs_opt import Adatbazis, Feladat
from forgacs_opt.erzekenyseg import bootstrap, taylor_illesztes, tornado, valtozatok
from test_genetikus import GEP

DB = str(Path(__file__).parents[1] / "adat" / "adatbazis_kitoltve.xlsx")


@pytest.fixture(scope="module")
def db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Adatbazis(DB)


def test_valtozatok_csak_feltetelezesekre(db):
    tenyezok = lambda mid: {v.tenyezo for v in valtozatok(db.szerszam(mid))}
    # M04: mérésből illesztett erő- és Ra-modell → sem γ, sem κr, sem Ra-szorzó
    assert not any(t.startswith(("γ", "κr", "Ra-szorzó")) for t in tenyezok("M04"))
    # M03: katalógusos Kienzle (γ, κr feltételezés) és geometriai Ra-becslés
    assert {"γ – effektív homlokszög", "κr – főél-elhelyezési szög", "Ra-szorzó (geometriai becslés)"} <= tenyezok("M03")


def test_taylor_illesztes_az_excellel_egyezik(db):
    k = pd.read_excel(DB, sheet_name="Kiserletek")
    d = k[k.Parositas_ID == "P04"][["vc_m_min", "f_mm_ford", "ap_mm", "T_min"]].dropna()
    t = db.szerszam("M03").taylor
    assert taylor_illesztes(*d.to_numpy(float).T) == pytest.approx((t.Cv, t.m, t.yv, t.xv), rel=1e-9)


def test_tornado_iranyok(db):
    t = tornado(Feladat(D=80, L=200, ap=2.5, Ra_max=6.3), db.szerszam("M03"), GEP, db.gazdasagi_alap(), cel="K")
    sor = lambda tenyezo, szint: t[(t.tenyezo == tenyezo) & (t.szint == szint)].iloc[0]
    # drágább gép → nagyobb költség; a mellékidő csak a szintet tolja el, az optimum helyét nem
    assert sor("K_M – gép + kezelő", "+20 %").d_cel_pct > 0
    m = sor("t_mell – mellékidő", "+50 %")
    assert m.d_cel_pct > 0 and abs(m.d_vc_pct) < 1e-9 and m.veszteseg_pct == pytest.approx(0, abs=1e-9)
    # nagyobb Ra-szorzó → kisebb előtolás, és az alap-optimum már nem megengedett (sértené az Ra-korlátot)
    r = sor("Ra-szorzó (geometriai becslés)", "×1,5")
    assert r.d_f_pct < 0 and pd.isna(r.veszteseg_pct)
    # a veszteség sosem negatív (a módosított modell saját optimuma a legjobb)
    assert (t.veszteseg_pct.dropna() >= -1e-6).all()


def test_bootstrap(db):
    k = pd.read_excel(DB, sheet_name="Kiserletek")
    b = bootstrap(k[k.Parositas_ID == "P06"], Feladat(D=60, L=150, ap=1.0, Ra_max=3.2), db.szerszam("M04"),
                  GEP, db.gazdasagi_alap(), n=20, seed=1, celok=("K",))
    assert len(b) == 20 and (b.m > 0).all()
    assert b.K.median() == pytest.approx(961, rel=0.05)


def test_empirikus_ra_valtozat_e01():
    """B6: az empirikus Ra = 31,5·f^b (Gombár 2026, C45) mellett az E01 költségoptimuma f ≈ 0,28, K ≈ +4%
    (claude.ai-becslés: f 0,279, vc 300, K 377,4); az E03 (Ra 1,6) így a mért f-tartományban nem oldható meg."""
    import copy
    import warnings
    from forgacs_opt import Adatbazis, Feladat, Gep, optimalizal
    from forgacs_opt.modellek import HatvanyRa
    warnings.simplefilter("ignore")
    db = Adatbazis("adat/adatbazis_kitoltve.xlsx")
    gazd = db.gazdasagi_alap()
    gep = Gep(P_max=25, eta=0.8, n_min=50, n_max=4000, f_min=0.05, f_max=0.6, M_max=200)
    sz = copy.deepcopy(db.szerszam("M03"))
    sz.ra = HatvanyRa()
    e = optimalizal(Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=6.3), sz, gep, gazd, cel="K")
    assert abs(e["f"] - 0.2804) < 0.002 and abs(e["K"] / 362.19 - 1.041) < 0.003
    assert optimalizal(Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=1.6), sz, gep, gazd, cel="K") is None
