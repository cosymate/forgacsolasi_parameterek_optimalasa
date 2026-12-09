"""D2 – éltartam-bemenet: biztonságos képlet-értelmező, család vs képlet, inverz képlet, ponttábla-segédek."""
import numpy as np
import pandas as pd
import pytest

from forgacs_opt.eltartam import (ColdingEltartam, KepletModell, azonosithatosag, darab_bol, egyszeru_taylor,
                                  ellenoriz, ellenoriz_mintakon, hozzaad, katalogus_bol, kiterjesztett_taylor,
                                  korrekcios_szorzo, pont, uj_ponttabla)
from forgacs_opt.kepletertelmezo import Keplet, KepletHiba
from forgacs_opt.muveletelem import muveletelem

SANDVIK = {10: 1.11, 15: 1.0, 20: 0.93, 25: 0.88, 30: 0.84, 45: 0.75, 60: 0.70}     # S2 H 71 = S1 18. o.


@pytest.mark.parametrize("rossz", [
    "__import__('os').system('dir')", "vc.__class__", "(lambda x: x)(vc)", "vc[0]", "'szoveg'", "open('x')",
    "exp(vc, f)", "vc if f else 1", "vc < f", "max(vc)", "eval('1')", "[vc]", "T = = vc", "",
])
def test_kepletertelmezo_elutasit(rossz):
    with pytest.raises(KepletHiba):
        Keplet(rossz, ("vc", "f", "ap"))


def test_kepletertelmezo_szamol_es_tizedesvesszo():
    k = Keplet("T = 1,2e9 * vc^-4.5 * f**-2.7 + 0*ap", ("vc", "f", "ap"))
    assert k.hasznalt == {"vc", "f", "ap"}
    assert float(k(vc=300.0, f=0.3, ap=2.0)) == pytest.approx(1.2e9 * 300 ** -4.5 * 0.3 ** -2.7)
    assert float(Keplet("max(vc, f) + log(e) + sqrt(4) + pi*0", ("vc", "f"))(vc=2.0, f=3.0)) == pytest.approx(6.0)
    with pytest.raises(KepletHiba, match="hiányzik"):
        k(vc=1.0)


def test_csalad_es_keplet_azonos():
    """D.10/5: ugyanaz a Taylor-modell családként és szabad képletként."""
    csalad = kiterjesztett_taylor(Cv=422.03, m=0.2876, yv=0.5987, xv=0.2185)
    keplet = KepletModell("T = (422.03 / (vc * f**0.5987 * ap**0.2185))**(1/0.2876)", ("vc", "f", "ap"))
    v = {"vc": np.array([200.0, 300.0, 400.0]), "f": np.array([0.2, 0.3, 0.4]), "ap": 2.5}
    assert np.allclose(csalad.T(v), keplet.T(v), rtol=1e-12)
    m, C, kitevok = csalad.taylor_alak()
    assert m == pytest.approx(0.2876) and C == pytest.approx(422.03) and kitevok["f"] == pytest.approx(0.5987)
    # 2026-10-28: a tisztán hatványszorzat alakú képletet a program felismeri → az egzakt megoldó is használható
    assert csalad.log_konvex and keplet.log_konvex
    b0, b = keplet.loglin
    assert b0 == pytest.approx(csalad.loglin[0], rel=1e-10)
    assert all(b[k] == pytest.approx(csalad.loglin[1][k], rel=1e-10, abs=1e-12) for k in ("vc", "f", "ap"))
    nem_monom = KepletModell("T = 1e9*vc**-4 * (1 - 0.5*exp(-((vc-290)/30)**2))", ("vc",))
    assert not nem_monom.log_konvex


def test_inverz_keplet_colding_szeru():
    """vc = g(T, he) alak: a T-t numerikusan keresi – egyezik a Colding zárt alakjával."""
    c = ColdingEltartam(6.388, -1.813, 0.704, 0.3875, -0.1521)
    k = KepletModell("vc = exp(6.388 - (log(he) + 1.813)**2/(4*0.704) - (0.3875 + 0.1521*log(he))*log(T))",
                     ("vc", "he"))
    v = {"vc": np.array([200.0, 330.0, 450.0]), "he": np.array([0.4, 0.3, 0.17])}
    assert np.allclose(k.lnT(v), c.lnT(v), atol=1e-9)


def test_egyszeru_taylor_es_mintaellenorzes():
    t = egyszeru_taylor(C_T=400.0, m=0.25)
    assert float(t.T({"vc": 400.0})) == pytest.approx(1.0)
    rossz = KepletModell("T = vc / 10", ("vc", "f"))                        # T nő vc-vel – szokatlan
    assert any("NŐ" in u for u in ellenoriz_mintakon(rossz, {"vc": (100, 400), "f": (0.1, 0.4)}))


def test_korrekcio_forras_szampeldai():
    assert 225 * float(korrekcios_szorzo(20, SANDVIK)) == pytest.approx(209.25)           # S2 H 71 példája
    # T_ref = 10 min-es (Seco Jetstream) sorból a 15 min-es pont: vc_10 · k(15)/k(10) = vc_10/1,11
    p = katalogus_bol(330.0, 10.0, {"f": 0.3, "ap": 3.0}, SANDVIK, T_ertekek=[15.0])
    assert p[0]["forras"] == "katalógus" and p[1]["forras"] == "katalógus – származtatott"   # D5: címkék
    assert p[0]["suly"] == 1.0 and p[1]["suly"] == 1.0                              # S43 MÓDOSÍTVA, 2026-11-27
    assert p[1]["vc"] == pytest.approx(330.0 / 1.11)
    # a teljes táblából m = −meredekség(ln k – ln T) ≈ 0,258
    T = np.array(sorted(SANDVIK), float)
    m = -np.polyfit(np.log(T), np.log([SANDVIK[t] for t in sorted(SANDVIK)]), 1)[0]
    assert m == pytest.approx(0.2584, abs=5e-4)


def test_darab_bol_es_ponttabla():
    m = muveletelem("hosszesztergalas")
    geom = {"D": 60.0, "L": 150.0, "ap": 2.0}
    p = darab_bol(30, {"vc": 230.0, "f": 0.35}, m, geom, forras="uzem")      # régi kód címkeként (D5)
    t_g = np.pi * 60 * 150 / (1000 * 230 * 0.35)
    assert p["T"] == pytest.approx(30 * t_g) and p["ap"] == 2.0 and p["forras"] == "uzem"
    t = hozzaad(uj_ponttabla(("vc", "f", "ap")), [p, pont({"vc": 200.0, "f": 0.35, "ap": 2.0}, 21.0)])
    assert list(t["id"]) == [1, 2]
    jo, allando, _ = azonosithatosag(t, ("vc", "f", "ap"))
    assert jo == ["vc"] and allando == {"f": pytest.approx(0.35), "ap": pytest.approx(2.0)}
    t2 = hozzaad(t, [pont({"vc": 200.0, "f": 0.35, "ap": 2.0}, 18.0)])
    assert any("ismétlés" in h for h in ellenoriz(t2, ("vc", "f", "ap")))
    t3 = t2.copy(); t3.loc[0, "T"] = -1
    assert any("Nem pozitív" in h for h in ellenoriz(t3, ("vc", "f", "ap")))
