"""D1 – műveletelem-könyvtár: kézzel ellenőrzött főidők, korlátok, és az esztergálás egyezése a régi folyamatmodullal."""
import math

import numpy as np
import pytest

from forgacs_opt.folyamat import Gep
from forgacs_opt.kepletertelmezo import KepletHiba
from forgacs_opt.muveletelem import Korlatadat, MUVELETELEMEK, Szerszamadat, muveletelem

GEP = Gep(P_max=15.0, eta=1.0, n_min=50, n_max=4000, f_min=0.05, f_max=0.6, M_max=200.0)


def test_esztergalas_foido_es_regi_egyezes():
    m = muveletelem("hosszesztergalas")
    g = m.geometria({"D": 60.0, "L": 150.0, "ap": 2.5})
    x = {"vc": 285.5, "f": 0.4}
    assert m.foido(x, g) == pytest.approx(math.pi * 60 * 150 / (1000 * 285.5 * 0.4))     # 0,2476 min
    # a régi folyamatmodul (B-terv) ugyanazt adja: n, t_L, Fc, Pc, M, Ra
    from forgacs_opt.folyamat import Feladat, Szerszam
    from forgacs_opt.modellek import GeometriaiRa, KienzleModell, TaylorModell
    from forgacs_opt.folyamatmodul import ALAPERTELMEZETT
    regi_sz = Szerszam(eltartam=TaylorModell(Cv=400, m=0.25), ero=KienzleModell(2000, 0.15, 95.0, 7.0, 0.0),
                       ra=GeometriaiRa(0.8))
    regi = ALAPERTELMEZETT.jellemzok(np.array(285.5), np.array(0.4), Feladat(D=60, L=150, ap=2.5), regi_sz, GEP)
    uj = m.jellemzok(x, g, Szerszamadat(r_eps=0.8, kappa_r=95.0, kc11=2000, mc=0.15, gamma=7.0), GEP)
    for k_regi, k_uj in (("n", "n"), ("t_L", "t_g"), ("Fc", "Fc"), ("Pc", "Pc"), ("M", "M"), ("Ra", "Ra")):
        assert float(uj[k_uj]) == pytest.approx(float(regi[k_regi]), rel=1e-12)


def test_esztergalas_korlatok_es_seco_ra():
    m = muveletelem("hosszesztergalas")
    g = m.geometria({"D": 60.0, "L": 150.0, "ap": 2.5})
    sz = Szerszamadat(r_eps=0.8, kc11=2000, mc=0.15, ra_modell="seco", f_min=0.12, f_max=0.6, ap_max=4.0)
    x = {"vc": np.array(375.0), "f": np.array(0.3)}
    j = m.jellemzok(x, g, sz, GEP)
    assert float(j["Ra"]) == pytest.approx(0.3 ** 2 * 50 / 0.8)                        # 5,625 µm (Seco 103. o.)
    kh = m.korlatok(j, x, g, sz, GEP, Korlatadat(Ra_max=6.3))
    assert {"n_max", "lapka_f_max", "lapka_f_min", "lapka_ap_max", "teljesitmeny", "nyomatek", "Ra"} <= set(kh)
    assert float(kh["lapka_ap_max"]) == pytest.approx(2.5 / 4.0)
    # erőadat nélkül nincs teljesítménykorlát
    kh2 = m.korlatok(m.jellemzok(x, g, Szerszamadat(r_eps=0.8), GEP), x, g, Szerszamadat(r_eps=0.8), GEP, Korlatadat())
    assert "teljesitmeny" not in kh2


def test_furas_foido_es_teljesitmeny():
    m = muveletelem("furas")
    g = m.geometria({"d": 10.0, "L": 30.0})
    assert g["l_r"] == pytest.approx(3.0)                                                # 0,3·d
    x = {"vc": 110.0, "f": 0.2}
    n = 1000 * 110 / (math.pi * 10)
    assert m.foido(x, g) == pytest.approx(33.0 / (0.2 * n))
    sz = Szerszamadat(kappa_r=70.0, kc11=1600, mc=0.25)
    j = m.jellemzok(x, g, sz, GEP)
    kc = 1600 * (0.1 * math.sin(math.radians(70))) ** -0.25
    assert float(j["Pc"]) == pytest.approx(0.2 * 110 * 10 * kc / 240000)
    assert float(j["M"]) == pytest.approx(float(j["Pc"]) * 30000 / (math.pi * n))


def test_homlokmaras_foido_es_forgacsvastagsag():
    m = muveletelem("homlokmaras")
    g = m.geometria({"L": 300.0, "D_c": 80.0, "z": 6, "ae": 60.0, "ap": 2.0})
    assert g["l_be"] == pytest.approx(42.0)                                               # D_c/2 + 2
    x = {"vc": 250.0, "fz": 0.15}
    n = 1000 * 250 / (math.pi * 80)
    assert m.foido(x, g) == pytest.approx(342.0 / (0.15 * 6 * n))
    hm = m.kozepes_forgacsvastagsag(0.15, g, 90.0)
    assert hm == pytest.approx(180 * 60 * 0.15 / (math.pi * 80 * math.degrees(math.asin(0.75))))
    j = m.jellemzok(x, g, Szerszamadat(kappa_r=90.0, kc11=1600, mc=0.25), GEP)
    assert float(j["Pc"]) == pytest.approx(2.0 * 60 * (0.15 * 6 * n) * 1600 * hm ** -0.25 / 60e6)
    with pytest.raises(ValueError, match="fogásszélesség"):
        m.geometria({"L": 300.0, "D_c": 50.0, "z": 4, "ae": 60.0, "ap": 2.0})


def test_egyeni_foido_keplet():
    m = muveletelem("egyeni")
    g = m.geometria({"vc_min": 100, "vc_max": 400, "f_min": 0.1, "f_max": 0.5, "p1": 60.0, "p2": 150.0,
                     "foido_keplet": "t = pi*p1*p2/(1000*vc*f)"})
    e = muveletelem("hosszesztergalas")
    x = {"vc": 285.5, "f": 0.4}
    assert m.foido(x, g) == pytest.approx(e.foido(x, {"D": 60.0, "L": 150.0}))
    with pytest.raises(KepletHiba):
        m.geometria({"vc_min": 1, "vc_max": 2, "f_min": 1, "f_max": 2, "foido_keplet": "p1*vc"})   # p1 nincs megadva


def test_altalanos_muvelet_egyezik_a_beepitettel():
    """E.5: a hosszesztergálás sablonja általános műveletként (saját változók, főidő- és korlátképlet) ugyanazt az
    optimumot adja, mint a beépített műveletelem (azonos keresési tartomány, n_max-korlát képletként)."""
    import copy
    from forgacs_opt.feladatleiro import betolt
    from forgacs_opt.muveletelem import sablon
    from forgacs_opt.optimum import optimalizal
    from forgacs_opt.peldak import pelda
    d = pelda("c45_katalogus")
    d["korlatok"], d["szerszam"] = {}, {}
    fel, _, _, _, _ = betolt(d)
    hat = fel.muveletelem.keresesi_hatarok(fel.muveletelem.geometria(d["geometria"]), fel.szerszam, fel.gep)
    a = optimalizal(fel, "K_m", "pso")["eredmenyek"]["pso"]
    d2 = copy.deepcopy(d)
    d2["muveletelem"] = "egyeni"
    d2["geometria"] = sablon("hosszesztergalas", d["geometria"], d["gep"])
    for v in d2["geometria"]["valtozok"]:
        v["min"], v["max"] = hat[v["nev"]]
    fel2, _, _, _, _ = betolt(d2)
    assert [v.nev for v in fel2.muveletelem.valtozok] == ["vc", "f"] and "ap" in fel2.muveletelem.eltartam_valtozok
    b = optimalizal(fel2, "K_m", "pso")["eredmenyek"]["pso"]
    assert b["K_m"] == pytest.approx(a["K_m"], rel=1e-6) and b["vc"] == pytest.approx(a["vc"], rel=1e-4)
    with pytest.raises(ValueError, match="foglalt"):
        muveletelem("egyeni", {"valtozok": [{"nev": "exp", "min": 1, "max": 2}]})


def test_hianyzo_kotelezo_adat_es_konyvtar():
    assert set(MUVELETELEMEK) == {"hosszesztergalas", "furas", "homlokmaras", "egyeni"}
    with pytest.raises(ValueError, match="Fogásmélység"):
        muveletelem("hosszesztergalas").geometria({"D": 60, "L": 100})
    with pytest.raises(ValueError):
        muveletelem("esztergalas_belso")
