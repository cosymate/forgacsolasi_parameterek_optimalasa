"""D3 – modellalkotás a pontokból: log-lineáris (C45-katalógus), GP (független képletekkel ellenőrizve), választás."""
import warnings

import numpy as np
import pandas as pd
import pytest

from forgacs_opt.eltartam import hozzaad, pont, uj_ponttabla
from forgacs_opt.eltartam.gyartoi import Gyartoi
from forgacs_opt.modellalkotas import GPModell, loglin_illeszt, modellt_epit
from forgacs_opt.modellalkotas.gp import _GPMag, matern52
from forgacs_opt.muveletelem import Szerszamadat, muveletelem

ESZT = muveletelem("hosszesztergalas")
GEOM = {"D": 60.0, "L": 150.0, "ap": 2.5}


def _tabla(vc, f, T, ap=2.5):
    return hozzaad(uj_ponttabla(ESZT.eltartam_valtozok),
                   [pont({"vc": a, "f": b, "ap": ap}, c) for a, b, c in zip(vc, f, T)])


def test_c45_katalogus_loglin():
    """D.12/7: b = (24,099; −3,9255; −1,5463), m = 0,2547, y_v = 0,394; max |maradék| 4,3%."""
    t = hozzaad(uj_ponttabla(ESZT.eltartam_valtozok), Gyartoi().c45_pontok())
    r = modellt_epit(t, ESZT, GEOM, Szerszamadat(r_eps=0.8))
    mod = r.modell
    assert r.valasztott == "loglin" and r.valtozok == ["vc", "f"] and r.allando == {"ap": 2.5}
    assert mod.b0 == pytest.approx(24.099, abs=5e-4)
    assert mod.b["vc"] == pytest.approx(-3.9255, abs=5e-4) and mod.b["f"] == pytest.approx(-1.5463, abs=5e-4)
    m, C, y = mod.taylor_alak()
    assert m == pytest.approx(0.2547, abs=1e-4) and y["f"] == pytest.approx(0.394, abs=1e-3)
    lnT = np.log(t["T"].to_numpy(float))
    e = lnT - mod.lnT({k: t[k].to_numpy(float) for k in ("vc", "f")})
    assert np.max(np.abs(np.expm1(e))) == pytest.approx(0.043, abs=0.002)
    assert mod.p_ertek < 1e-4 and set(mod.parameter_ki()) == {"b0", "vc", "f"}
    assert mod.doboz == {"vc": (262.5, 435.0), "f": (0.2, 0.4)} and mod.burok is not None
    assert any("ap a pontokban állandó" in u for u in r.uzenetek)


def test_loglin_loo_zart_alak_egyezik_az_ujrailleszessel():
    rng = np.random.default_rng(1)
    lnX = np.log(np.column_stack([rng.uniform(150, 450, 12), rng.uniform(0.15, 0.5, 12)]))
    lnT = 24 - 3.9 * lnX[:, 0] - 1.5 * lnX[:, 1] + rng.normal(0, 0.1, 12)
    w = rng.uniform(0.5, 1.5, 12)
    _, loo = loglin_illeszt(lnT, lnX, ["vc", "f"], w)
    for i in (0, 5, 11):
        m = np.arange(12) != i
        mod, _ = loglin_illeszt(lnT[m], lnX[m], ["vc", "f"], w[m])
        pred = mod.lnT({"vc": np.exp(lnX[i, 0]), "f": np.exp(lnX[i, 1])})
        assert loo[i] == pytest.approx(lnT[i] - float(pred), rel=1e-9)


def test_gp_likelihood_es_hatareset():
    """A log-marginális likelihood a R&W (2.43) alternatív alakjával is ugyanaz; σ_f → 0 esetén a GP a súlyozott
    log-lineáris regresszióvá egyszerűsödik (a trend β̂-ja = WLS)."""
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(10, 2)); y = 1.0 - 0.8 * Z[:, 0] + 0.3 * Z[:, 1] + rng.normal(0, 0.1, 10)
    w = rng.uniform(0.5, 2.0, 10)
    g = _GPMag(Z, y, w, np.array([0.7, 1.3]), 0.3, 0.02)
    Ky = matern52(Z, Z, np.array([0.7, 1.3]), 0.3) + np.diag(0.02 / w) + 1e-10 * np.eye(10)
    H = np.column_stack([np.ones(10), Z]).T
    Ki = np.linalg.inv(Ky); A = H @ Ki @ H.T
    C = Ki @ H.T @ np.linalg.inv(A) @ H @ Ki
    lml = (-0.5 * y @ Ki @ y + 0.5 * y @ C @ y - 0.5 * np.linalg.slogdet(Ky)[1] - 0.5 * np.linalg.slogdet(A)[1]
           - 0.5 * (10 - 3) * np.log(2 * np.pi))
    assert g.lml == pytest.approx(lml, rel=1e-8)
    g0 = _GPMag(Z, y, w, np.array([1.0, 1.0]), 1e-12, 0.02)
    X = np.column_stack([np.ones(10), Z])
    beta_wls = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * y))
    assert np.allclose(g0.beta, beta_wls, atol=1e-6)


def test_gp_tavol_a_ponttol_a_trendhez_ter_vissza():
    rng = np.random.default_rng(3)
    vc = np.exp(rng.uniform(np.log(150), np.log(500), 20)); f = np.exp(rng.uniform(np.log(0.15), np.log(0.5), 20))
    lnT = 24 - 3.9 * np.log(vc) - 1.5 * np.log(f) - 2.5 * (np.log(vc) - np.log(300)) ** 2 + rng.normal(0, 0.05, 20)
    gp = GPModell(lnT, np.column_stack([np.log(vc), np.log(f)]), ["vc", "f"])
    v = {"vc": np.array([300.0]), "f": np.array([0.3])}
    assert float(gp.lnT_szoras(v)) < 0.15
    tavol = {"vc": np.array([5000.0]), "f": np.array([0.3])}            # messze a pontoktól: nagy bizonytalanság
    assert float(gp.lnT_szoras(tavol)) > 3 * float(gp.lnT_szoras(v))


@pytest.mark.parametrize("igazsag, vart, arany", [("hatvany", "loglin", 0.8), ("gorbult", "gp", 0.8)])
def test_ismert_igazsag_modellvalasztas(igazsag, vart, arany):
    """D.10/2 kicsiben: hatványfüggvényes igazságnál a log-lineáris, görbültnél a GP nyer (egy-SE szabály)."""
    warnings.simplefilter("ignore")
    gyoz = 0
    for s in range(10):
        rng = np.random.default_rng(100 + s)
        vc = np.exp(rng.uniform(np.log(150), np.log(500), 20)); f = np.exp(rng.uniform(np.log(0.15), np.log(0.5), 20))
        lnT = 24 - 3.9 * np.log(vc) - 1.5 * np.log(f)
        if igazsag == "gorbult":
            lnT = lnT - 2.5 * (np.log(vc) - np.log(300)) ** 2
        T = np.exp(lnT + rng.normal(0, 0.1, 20))
        r = modellt_epit(_tabla(vc, f, T), ESZT, GEOM, jeloltek=("loglin", "gp"))
        gyoz += r.valasztott == vart
    assert gyoz >= arany * 10


def test_azonosithatosag_es_hibak():
    r = modellt_epit(_tabla([200, 250, 300], [0.25, 0.25, 0.25], [40, 18, 9]), ESZT, GEOM)
    assert r.valtozok == ["vc"] and any("rögzítve 0,25" in u for u in r.uzenetek)
    with pytest.raises(ValueError, match="vágósebesség nem változik"):
        modellt_epit(_tabla([200, 200], [0.2, 0.3], [20, 15]), ESZT, GEOM)
    with pytest.raises(ValueError, match="Kevés pont|legalább"):
        modellt_epit(_tabla([200, 250], [0.2, 0.3], [20, 9]), ESZT, GEOM)


def test_colding_jelolt_m03_pontokon():
    from forgacs_opt import Adatbazis
    warnings.simplefilter("ignore")
    k = Adatbazis("adat/adatbazis_kitoltve.xlsx").kiserletek("P04")
    t = _tabla(k["vc_m_min"], k["f_mm_ford"], k["T_min"], ap=None)
    t["ap"] = k["ap_mm"].to_numpy()
    r = modellt_epit(t, ESZT, {"D": 80.0, "L": 200.0, "ap": 2.5}, Szerszamadat(r_eps=0.8, kappa_r=95.0),
                     jeloltek=("loglin", "colding"))
    c = next(j for j in r.jeloltek if j.kod == "colding")
    assert c.modell is not None and c.stat()["nem_josolhato"] == 1                   # a legkisebb he-jű pont (B3)
    assert c.stat()["loo_median_pct"] == pytest.approx(12.4, abs=0.2)
    lin = next(j for j in r.jeloltek if j.kod == "loglin")
    assert lin.stat()["loo_median_pct"] == pytest.approx(19.7, abs=0.2)                # = B3 Taylor LOO
