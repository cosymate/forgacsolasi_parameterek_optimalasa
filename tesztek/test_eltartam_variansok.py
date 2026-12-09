"""Éltartam-modell variánsok (MUNKACSOMAG A2, A3): egyszerű Taylor, Colding."""
import warnings
from pathlib import Path

import pytest

from forgacs_opt import Adatbazis, Feladat, Gep, GABeallitas, TobbfogasosFeladat, optimalizal
from forgacs_opt.futtatas import futtat, valaszthato_modellek
from forgacs_opt.modellek import EgyszeruTaylor, Tartomany

DB = str(Path(__file__).parents[1] / "adat" / "adatbazis_kitoltve.xlsx")
NAGY_GEP = Gep(P_max=1e6, eta=1.0, n_min=1, n_max=1e6, f_min=0.01, f_max=5.0)


@pytest.fixture(scope="module")
def db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Adatbazis(DB)


# ------------------------------------------------------------------ A2 – egyszerű Taylor
def test_egyszeru_taylor_betoltes(db):
    t = db.szerszam("M06").eltartam
    assert isinstance(t, EgyszeruTaylor) and t.tipus == "taylor_egyszeru"
    assert (t.f_ref, t.ap_ref) == (0.1, 0.5)
    assert db.osszefoglalo().loc["M06", "modelltipus"] == "taylor_egyszeru"
    assert db.osszefoglalo().loc["M03", "modelltipus"] == "taylor_kiterjesztett"     # üres cella = kiterjesztett
    assert "M06" in valaszthato_modellek(db).index


def test_egyszeru_taylor_hianyzo_referencia():
    with pytest.raises(ValueError, match="f_ref és ap_ref hiányzik"):
        EgyszeruTaylor(C=500, m=0.3, tartomany=Tartomany(50, 500, 0.1, 0.3, 0.5, 0.5))


@pytest.mark.parametrize("modszer", ["racs", "ga"])
@pytest.mark.parametrize("cel", ["K", "t_d"])
def test_egyszeru_taylor_zart_kepletes_optimum(db, modszer, cel):
    """Korlátok nélkül az egyszerű Taylor-modell optimuma a zárt képlet: T_E ill. T_P, vc = C / T^m, f = f_ref."""
    sz, gazd = db.szerszam("M06"), db.gazdasagi_alap()
    t = sz.eltartam
    T_vart = (1 / t.m - 1) * (gazd.t_cs + gazd.K_S / gazd.K_M if cel == "K" else gazd.t_cs)
    e = optimalizal(Feladat(D=60, L=150, ap=0.5), sz, NAGY_GEP, gazd, cel=cel, modszer=modszer,
                    **({"beallitas": GABeallitas(seed=1)} if modszer == "ga" else {}))
    assert e["f"] == pytest.approx(0.1, rel=1e-12)                 # az előtolás rögzített
    assert e["T"] == pytest.approx(T_vart, rel=2e-3)
    assert e["vc"] == pytest.approx(t.Cv / T_vart ** t.m, rel=1e-3)


def test_egyszeru_taylor_mas_fogasmelysegen_nem_ervenyes(db):
    sz, gazd = db.szerszam("M06"), db.gazdasagi_alap()
    assert optimalizal(Feladat(D=60, L=150, ap=1.0), sz, NAGY_GEP, gazd) is None
    r = futtat(db, "M06", Feladat(D=60, L=150, ap=0.5), NAGY_GEP, gazd, modszer="racs")
    assert any(s.startswith("Egyszerű Taylor-modell") for s in r["figyelmeztetesek"])
    assert r["eredmenyek"]["K"]["f"] == pytest.approx(0.1)


# ------------------------------------------------------------------ A3 – Colding
FORRAS_44 = {"K": 6.388, "H": -1.813, "M": 0.704, "N0": 0.3875, "L": -0.1521}     # értekezés 4.4. tábla (ln T)
FORRAS_46 = {"K": 6.136, "H": -1.331, "M": 0.610, "N0": 0.4985, "L": -0.2887}     # értekezés 4.6. tábla (ln vc)


def _p04():
    import pandas as pd
    k = pd.read_excel(DB, sheet_name="Kiserletek")
    return k[k.Parositas_ID == "P04"][["vc_m_min", "f_mm_ford", "ap_mm", "T_min"]].dropna().to_numpy(float).T


def test_colding_illesztes_lnT_a_forrast_adja_vissza():
    """Az ln T-re illesztett állandók 1 %-on belül a forrás 4.4. táblázatáét adják, és a hibájuk NEM nagyobb
    (a pontos legkisebb négyzetes minimum RMS-e 0,18019, a forrásállandóké 0,18071)."""
    import numpy as np
    from forgacs_opt.folyamatmodul import ALAPERTELMEZETT
    from forgacs_opt.illesztes import colding_illesztes, _colding_lnT
    vc, f, ap, T = _p04()
    r = colding_illesztes(vc, f, ap, T, r_eps=0.8, kappa_r_deg=95, irany="lnT")
    for k, v in FORRAS_44.items():
        assert r[k] == pytest.approx(v, rel=1e-2), k
    assert r["nevezo_pozitiv"] and r["rms"] == pytest.approx(0.1802, abs=1e-4)
    X = np.log(ALAPERTELMEZETT.ekvivalens_forgacsvastagsag(f, ap, 0.8, 95))
    forras_rms = np.sqrt(np.mean((_colding_lnT(list(FORRAS_44.values()), X, np.log(vc)) - np.log(T)) ** 2))
    assert r["rms"] <= forras_rms


def test_colding_illesztes_lnvc_a_forrast_adja_vissza():
    from forgacs_opt.illesztes import colding_illesztes
    r = colding_illesztes(*_p04(), r_eps=0.8, kappa_r_deg=95, irany="lnvc")
    for k, v in FORRAS_46.items():
        assert r[k] == pytest.approx(v, rel=1e-2), k        # tényleges eltérés ≤ 0,62 % (a forrás 3 tizedesre kerekít)
    assert r["rms"] == pytest.approx(0.029, abs=1e-3)
    assert not r["nevezo_pozitiv"]          # ln vc-irányban a legkisebb he-nél N0 − L·X < 0 (a forrásnál is)


def test_colding_modell(db):
    import numpy as np
    from forgacs_opt.modellek import ColdingModell
    c = db.szerszam("M20").eltartam
    assert isinstance(c, ColdingModell) and c.tipus == "colding"
    assert (c.K, c.r_eps, c.kappa_r_deg) == (6.388, 0.8, 95.0)
    T = c.eltartam(250.0, 0.3, 2.5)
    assert c.sebesseg(T, 0.3, 2.5) == pytest.approx(250.0, rel=1e-12)            # T(vc) és vc(T) egymás inverze
    assert c.he_H == pytest.approx(np.exp(-1.813))
    assert bool(c.ervenyes(250.0, 0.3, 2.5))
    assert not bool(c.ervenyes(250.0, 0.3, 0.05))                                # ap ≤ rε(1 − cos κr): Woxén nem érvényes
    assert not bool(c.ervenyes(250.0, 0.6, 3.5))                                 # he > he_max
    v1, v2, f1, f2 = c.ervenyes_doboz(2.5)
    assert c.he(f1, 2.5) == pytest.approx(c.he_min, rel=1e-9) and c.he(f2, 2.5) == pytest.approx(c.he_max, rel=1e-9)
    assert any("he_H" in s for s in c.hataron(250.0, 0.15, 1.5))                 # kis he: a parabola bal ága


@pytest.mark.parametrize("cel", ["K", "t_d"])
def test_colding_optimum_ga_es_racs(db, cel):
    from test_genetikus import GEP
    sz, gazd = db.szerszam("M20"), db.gazdasagi_alap()
    fe = Feladat(D=80, L=200, ap=2.5, Ra_max=6.3)
    racs = optimalizal(fe, sz, GEP, gazd, cel=cel)
    ga = optimalizal(fe, sz, GEP, gazd, cel=cel, modszer="ga", beallitas=GABeallitas(seed=1))
    assert ga[cel] == pytest.approx(racs[cel], rel=2e-3)
    assert racs["modelltipus"] == "colding" and "he" in racs
    from forgacs_opt import referencia
    assert referencia.klasszikus(fe, sz, GEP, gazd, cel=cel) is not None


def test_levezetett_egyszeru_modell(db):
    ki = db.szerszam("M03").eltartam
    egy = EgyszeruTaylor.levezetett(ki, f_ref=0.3, ap_ref=2.5)
    assert egy.eltartam(250.0, 0.3, 2.5) == pytest.approx(ki.eltartam(250.0, 0.3, 2.5), rel=1e-12)
    assert (egy.f_ref, egy.ap_ref) == (0.3, 2.5)
