"""R-terv (konzultáció 2026-10-27): az általános út sablonjai, a szakaszos Taylor-modell (R2), a döntési sáv (R3), a
cellás optimumkeresés (R4), a modelldiagnosztika (J3) és a Johansson-eset ellenőrzése (J1)."""
import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from forgacs_opt.feladatleiro import betolt
from forgacs_opt.kepletertelmezo import Keplet
from forgacs_opt.kimenet import dontesi_sav
from forgacs_opt.modellalkotas import szakaszos
from forgacs_opt.modellalkotas.valasztas import modellt_epit
from forgacs_opt.muveletelem import muveletelem
from forgacs_opt.optimum import log_konvex_feladat, optimalizal, pont
from forgacs_opt.peldak import pelda
from forgacs_opt.sablonok import FOIDO_SABLONOK, altalanosra, feladat_sablon

sys.path.insert(0, str(Path(__file__).parent))
from test_iso3685_f4 import iso_feladat  # noqa: E402

warnings.simplefilter("ignore")


def _opt(d, cel="K_m", megoldo="auto"):
    fel, me, *_ = betolt(d)
    p = optimalizal(fel, cel, megoldo)
    return fel, me, p, p["eredmenyek"][p["ajanlott"]]


@pytest.mark.parametrize("nev", ["c45_katalogus", "uzemi_minta", "homlokmaras_minta", "furas_minta", "m03_keplet"])
def test_sablon_egyezik_a_beepitettel(nev):
    """A beépített műveletes feladat és ugyanez a sablonnal, általános alakban: azonos optimum (mindkét célfüggvény),
    és a log-konvexitás felismerése (egzakt megoldó) is azonos."""
    d = pelda(nev)
    for cel in ("K_m", "t_m"):
        f1, _, _, e1 = _opt(d, cel)
        f2, _, _, e2 = _opt(altalanosra(d), cel)
        assert e2[cel] == pytest.approx(e1[cel], rel=1e-6)
        assert log_konvex_feladat(f2) == log_konvex_feladat(f1)
        for v in f1.muveletelem.valtozok:
            assert e2[v.nev] == pytest.approx(e1[v.nev], rel=1e-4)


def test_iso_f4_sablonnal():
    """ISO 3685 F.4 sablonnal: a költségoptimum vc 132,9 m/min, K_m ≈ 148,0 – mint a beépített úton (G1)."""
    _, _, _, k = _opt(altalanosra(iso_feladat()))
    assert k["vc"] == pytest.approx(132.9, abs=0.5) and k["K_m"] == pytest.approx(148.0, rel=5e-3)


def test_johansson_sablonnal_j1():
    """J1: a Johansson et al. (2018) 22 pontja az esztergálási sablonnal, kézi log-lineáris modellel (ap az éltartamban):
    Cv 422,03 · m 0,2876 · y_f 0,5987 · y_ap 0,2185; költségoptimum vc 240,8, K_m 96,81 (K 362,2), a (330; 0,4)
    beállításhoz −12,8%. A felhasználó futtatásának 247,6 m/min / 94,14 Ft / −10,7%-a pontosan ap = 2,2 mm-mel jön ki."""
    d = altalanosra(pelda("m03_pontok"))
    d["eltartam"]["modell"] = "loglin"
    fel, me, _, k = _opt(d)
    m, C, y = me.modell.taylor_alak()
    assert m == pytest.approx(0.2876, abs=1e-4) and C == pytest.approx(422.03, rel=1e-3)
    assert y["f"] == pytest.approx(0.5987, abs=1e-4) and y["ap"] == pytest.approx(0.2185, abs=1e-4)
    assert k["vc"] == pytest.approx(240.8, abs=0.2) and k["K_m"] == pytest.approx(96.81, abs=0.02)
    r = pont(fel, {"vc": 330.0, "f": 0.4})
    assert 100 * (k["K_m"] / r["K_m"] - 1) == pytest.approx(-12.8, abs=0.1)
    d2 = copy.deepcopy(d)
    next(s for s in d2["geometria"]["segedmennyisegek"] if s["nev"] == "ap")["ertek"] = 2.2
    _, _, _, k2 = _opt(d2)
    assert k2["vc"] == pytest.approx(247.6, abs=0.2) and k2["K_m"] == pytest.approx(94.14, abs=0.02)


def test_colding_a_he_kepletevel_az_altalanos_uton():
    """R-terv: a Colding csak akkor jelölt, ha a he képlete segédmennyiségként meg van adva; ekkor az általános úton is
    ugyanazt adja, mint a beépített esztergálás (Johansson: a Colding nyer, K_m ≈ 88,77)."""
    d = altalanosra(pelda("m03_pontok"))
    _, me, _, k = _opt(d)
    assert me.valasztott == "colding" and k["K_m"] == pytest.approx(88.77, abs=0.02)
    d2 = copy.deepcopy(d)
    d2["geometria"]["segedmennyisegek"] = [s for s in d2["geometria"]["segedmennyisegek"] if s["nev"] != "he"]
    _, me2, *_ = betolt(d2)
    c = next(j for j in me2.jeloltek if j.kod == "colding")
    assert c.modell is None and "he" in c.ok and me2.valasztott != "colding"
    assert any("Colding-modell" in u for u in me2.uzenetek)          # J2: a felület kimondja, miért nincs Colding


def test_gorbultsegi_diagnosztika_j3():
    """J3: a Johansson-adatban az éltartam a he-vel nem monoton (Colding-féle H-görbe) – a program ezt felismeri."""
    d = pelda("m03_pontok")
    d["eltartam"]["modell"] = "loglin"
    _, me, *_ = betolt(d)
    assert any("H-görbe" in u and "Colding-modell jobban" in u for u in me.uzenetek)


def _szakaszos_adat(n=16, tores=250.0, m1=0.5, m2=0.2, zaj=0.05, seed=3):
    rng = np.random.default_rng(seed)
    vc = np.exp(np.linspace(np.log(120), np.log(450), n))
    lnT = np.where(vc < tores, np.log(40) - np.log(vc / tores) / m1, np.log(40) - np.log(vc / tores) / m2)
    return vc, lnT + rng.normal(0, zaj, n)


def _tabla(vc, lnT):
    import pandas as pd
    from forgacs_opt.eltartam.pontok import hozzaad, pont as pt, uj_ponttabla
    return hozzaad(uj_ponttabla(("vc", "f", "ap")), [pt({"vc": v, "f": 0.25, "ap": 2.5}, float(np.exp(l)), "meres")
                                                     for v, l in zip(vc, lnT)])


def test_szakaszos_taylor_ket_szakaszra_nyer_r5():
    """R5: két eltérő m-ű Taylor-szakaszból generált adatra a szakaszos modell nyer, a töréspont ±10%-on belül, a
    szakaszok kitevői visszajönnek."""
    vc, lnT = _szakaszos_adat()
    m = muveletelem("hosszesztergalas")
    me = modellt_epit(_tabla(vc, lnT), m, {"D": 60, "L": 150, "ap": 2.5})
    assert me.valasztott == "szakaszos"
    mod = me.modell
    assert len(mod.tau) >= 1 and abs(np.exp(mod.tau[0]) / 250.0 - 1) < 0.10
    ms = [x for _, x in mod.szakaszok()]
    assert ms[0] == pytest.approx(0.5, abs=0.05) and ms[-1] == pytest.approx(0.2, abs=0.03)


def test_egyetlen_taylorra_nem_szakaszos_r5():
    """R5: egyetlen Taylor-egyenesből (zajjal) generált adatra NEM a szakaszos modellt választja (egy-SE szabály)."""
    vc, lnT = _szakaszos_adat(m1=0.3, m2=0.3, zaj=0.08, seed=5)
    me = modellt_epit(_tabla(vc, lnT), muveletelem("hosszesztergalas"), {"D": 60, "L": 150, "ap": 2.5})
    assert me.valasztott != "szakaszos"
    sz = next(j for j in me.jeloltek if j.kod == "szakaszos")
    assert sz.modell is not None                                       # jelölt volt, csak nem nyert


def test_szakaszos_loo_mltanyos():
    """A szakaszos modell LOO-ja hajtásonként a teljes eljárást (töréspont helye és száma) újra futtatja (nincs NaN elég
    pontnál); a paraméterszám K = 1 + k + 3·n_b + 1 (CLAUDE.md X1, X1b)."""
    vc, lnT = _szakaszos_adat()
    mod, loo, p = szakaszos.illeszt(lnT, np.log(vc)[:, None], ["vc"])
    assert np.all(np.isfinite(loo)) and p == 1 + 1 + 3 * len(mod.tau) + 1


def test_cellas_keresés_ket_volgy_r5():
    """R4/R5: nem monoton (két völgyű) saját képleten a cellás keresés = GA = PSO a globális optimumot adja (248,0 m/min,
    45,70 Ft), és a helyi minimumot (337,7 m/min, 46,86 Ft) is megtalálja."""
    d = {"muveletelem": "egyeni", "geometria": {
        "valtozok": [{"nev": "vc", "egyseg": "m/min", "min": 150, "max": 450},
                     {"nev": "f", "egyseg": "mm/ford", "min": 0.1, "max": 0.6}],
        "segedmennyisegek": [{"nev": "D", "ertek": 60}, {"nev": "L", "ertek": 150},
                             {"nev": "ap", "ertek": 2.5, "eltartam": True}],
        "foido_keplet": "pi*D*L/(1000*vc*f)", "korlat_kepletek": [{"nev": "Ra", "keplet": "f**2/(32*0.8)*1000", "max": 6.3}]},
         "gazdasagi": {"K_M": 132.69, "K_S": 990, "t_cs": 2},
         "eltartam": {"mod": "keplet", "keplet": "T = 2.92e10 * vc**(-3.9255) * f**(-1.5463) * "
                                                  "(1 - 0.5*exp(-((vc-290)/30)**2))", "doboz": {"vc": [150, 450], "f": [0.1, 0.6]}},
         "beallitasok": {"seed": 1, "ervenyesseg": "doboz"}}
    fel, _, p, k = _opt(d)
    assert "egzakt" in p["nem_alkalmazhato"]
    for m in ("ga", "pso", "cellas"):
        assert p["eredmenyek"][m]["vc"] == pytest.approx(248.0, abs=0.5)
        assert p["eredmenyek"][m]["K_m"] == pytest.approx(45.705, abs=0.01)
    lok = p["eredmenyek"]["cellas"]["lokalis_minimumok"]
    assert len(lok) == 2 and lok[1]["vc"] == pytest.approx(337.7, abs=0.5) and lok[1]["K_m"] == pytest.approx(46.86, abs=0.01)


def test_cellas_egyezik_az_egzakttal():
    """O1: hatványfüggvényes esetben a cellás keresés az egzakt optimumot adja (C45-katalógus: 44,087 Ft)."""
    _, _, p, _ = _opt(pelda("c45_katalogus"))
    assert p["eredmenyek"]["cellas"]["K_m"] == pytest.approx(p["eredmenyek"]["egzakt"]["K_m"], rel=1e-6)
    assert len(p["eredmenyek"]["cellas"]["lokalis_minimumok"]) == 1


def test_dontesi_sav_r3():
    """R3: a két burkoló görbével számolt optimum: az óvatos (alsó) kisebb vc-t és nagyobb költséget ad, az optimista
    (felső) nagyobb vc-t és kisebb költséget; a középső a fő eredmény."""
    fel, _, _, k = _opt(pelda("c45_katalogus"))
    t = _opt(pelda("c45_katalogus"), "t_m")[3]
    sav = dontesi_sav(fel, {"K_m": k, "t_m": t})
    also, kozep, felso = (s["K_m"] for s in sav["sorok"])
    assert also["vc"] < kozep["vc"] < felso["vc"]
    assert also["K_m"] > kozep["K_m"] > felso["K_m"]
    assert kozep["K_m"] == pytest.approx(44.087, abs=0.01)


def test_monom_es_posinom_felismeres():
    """A képlet alakja a döntési változókban – az egzakt (geometriai programozási) megoldó feltétele."""
    v = ("vc", "f")
    assert Keplet("pi*D*L/(1000*vc*f)", ("vc", "f", "D", "L")).kategoria(v) == "monom"
    assert Keplet("kc11*(f*sin(kr*pi/180))**(-mc)*ap*f*vc/60000", ("vc", "f", "kc11", "kr", "mc", "ap")).kategoria(v) == "monom"
    assert Keplet("vc*f + 3*vc", v).kategoria(v) == "posinom"
    assert Keplet("vc - f", v).kategoria(v) is None
    assert Keplet("exp(vc)", v).kategoria(v) is None
    assert Keplet("pi*(D**2 - d**2)/(4000*vc*f)", ("vc", "f", "D", "d")).kategoria(v) == "monom"


@pytest.mark.parametrize("kod", list(FOIDO_SABLONOK))
def test_foido_sablonok_kezzel_szamolt_pontban(kod):
    """G8: minden főidő-sablon egy kézzel számolt mintapontban."""
    ert = {"hosszesztergalas": ({"D": 60, "L": 150, "ap": 2.5}, {"vc": 200, "f": 0.25}, np.pi * 60 * 150 / (1000 * 200 * 0.25)),
           "belso_esztergalas": ({"D": 40, "L": 80, "ap": 1}, {"vc": 150, "f": 0.2}, np.pi * 40 * 80 / (1000 * 150 * 0.2)),
           "furas": ({"d": 10, "L": 30, "l_r": 3}, {"vc": 100, "f": 0.2}, 33 * np.pi * 10 / (1000 * 100 * 0.2)),
           "homlokmaras": ({"L": 300, "D_c": 80, "z": 6, "ae": 60, "ap": 2, "l_be": 42}, {"vc": 250, "fz": 0.15},
                           342 * np.pi * 80 / (1000 * 250 * 0.15 * 6)),
           "sikesztergalas": ({"D": 100, "d": 20, "ap": 1}, {"vc": 200, "f": 0.2}, np.pi * (100 ** 2 - 20 ** 2) / (4000 * 200 * 0.2)),
           "menetvagas": ({"D": 20, "L": 30, "P": 2.5, "i": 8}, {"vc": 120}, 8 * np.pi * 20 * 30 / (1000 * 120 * 2.5))}[kod]
    g = feladat_sablon(kod, ert[0])
    for v in g["valtozok"]:
        v["min"], v["max"] = 0.01, 1000.0
    m = muveletelem("egyeni", g)
    assert float(m.foido(ert[1], m.geometria(g))) == pytest.approx(ert[2], rel=1e-12)
