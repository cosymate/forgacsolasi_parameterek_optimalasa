"""A forráshűségi döntések (CLAUDE.md X1–X13, Y1–Y5, Z1–Z4, 2026-11-17) tesztjei."""
import warnings

import numpy as np
import pytest

from forgacs_opt.feladatleiro import gazdasagi_kulcsok
from forgacs_opt.genetikus import GABeallitas, _mutacio, _sbx
from forgacs_opt.modellalkotas import szakaszos
from forgacs_opt.modellalkotas.valasztas import (Jelolt, hajtas_mse, suly_mse, takarekossagi_kulcs)
from forgacs_opt.raj import PSOBeallitas

warnings.simplefilter("ignore")


def test_ga_pso_alapertekek_a_forrasbol():
    """X11 (Deb 2011, 9. o.), X4/X12 (Clerc–Kennedy 2002, 70–71. o.)."""
    g = GABeallitas()
    assert (g.nepesseg, g.generaciok, g.p_keresztezes, g.eta_c, g.eta_m, g.p_mutacio) == (None, 100, 0.9, 10.0, 20.0, None)
    from forgacs_opt.genetikus import nepesseg_n            # V-2: N = max(100, 10·n) (Deb 2011, 9. o.; Deb 2000, 320. o.)
    assert [nepesseg_n(n) for n in (1, 2, 3, 10, 11, 20)] == [100, 100, 100, 100, 110, 200]
    p = PSOBeallitas()
    assert (p.raj, p.iteraciok, p.v_max) == (20, 2000, 1.0)


def test_sbx_egy_beta_szimmetrikus_es_tartomanyon_belul():
    """X3: Deb (2000) A.1–A.2 – egy u, egy β̄ → az utódok a szülők középpontjára szimmetrikusak (a keresztezett
    változókban), és sosem lépnek ki a [0, 1] tartományból."""
    rng = np.random.default_rng(3)
    p1, p2 = rng.random((2000, 3)), rng.random((2000, 3))
    c1, c2 = _sbx(rng, p1, p2, 10.0, 1.0)
    assert np.allclose(c1 + c2, p1 + p2, atol=1e-12)          # csere mellett is: az összeg megmarad
    assert np.all((c1 >= 0) & (c1 <= 1) & (c2 >= 0) & (c2 <= 1))


def test_sbx_beta_kezi_szamitas():
    """Egy változó, keresztezés biztosan: x₁ = 0,2, x₂ = 0,4 → β = 1 + 2·min(0,2; 0,6)/0,2 = 3."""
    class Rng:                     # a _sbx véletlenszám-sorrendje: páronkénti p_c, változónkénti 0,5, u, csere
        def __init__(self, ertekek):
            self.e = list(ertekek)

        def random(self, alak):
            return np.full(alak, self.e.pop(0))
    eta, u = 10.0, 0.7
    c1, c2 = _sbx(Rng([0.0, 0.0, u, 0.9]), np.array([[0.2]]), np.array([[0.4]]), eta, 1.0)
    beta = 3.0
    alfa = 2.0 - beta ** -(eta + 1)
    bq = (u * alfa) ** (1 / (eta + 1)) if u <= 1 / alfa else (1 / (2 - u * alfa)) ** (1 / (eta + 1))
    assert c1[0, 0] == pytest.approx(0.5 * (0.6 - bq * 0.2), abs=1e-14)
    assert c2[0, 0] == pytest.approx(0.5 * (0.6 + bq * 0.2), abs=1e-14)


def test_polinomialis_mutacio_egy_delta():
    """X3: Deb (2000) A.4 – egyetlen δ = min(x − x_l, x_u − x): a mutált érték |y − x| ≤ δ, tehát a tartományban marad."""
    rng = np.random.default_rng(5)
    X = rng.random((5000, 2))
    Y = _mutacio(rng, X, 20.0, 1.0)
    assert np.all(np.abs(Y - X) <= np.minimum(X, 1 - X) + 1e-12)


def test_parameterszam_es_kapu():
    """X1, X1b, Y1, Z1, Z2: K = 1 + k + 3·n_b + 1; a kapu n ≥ 2K – ISO F.4 (12 pont, k = 1): csak 1 töréspont;
    Johansson (22 pont, k = 3): 1 és 2 töréspont."""
    assert szakaszos.parameterszam(1, 1) == 6 and szakaszos.parameterszam(3, 2) == 11
    assert szakaszos.megengedett_toresszamok(12, 1) == [1]
    assert szakaszos.megengedett_toresszamok(22, 3) == [1, 2]
    assert szakaszos.megengedett_toresszamok(15, 3) == []


def test_sulyozott_mse_egyezik_ha_minden_suly_1():
    """Z4: minden súly 1 → a súlyozott MSE és SE a súlyozatlan (std(e², ddof=1)/√n)."""
    e = np.random.default_rng(1).normal(0, 0.2, 17)
    m, se = suly_mse(e, np.ones(17))
    assert m == pytest.approx(np.mean(e ** 2), rel=1e-12)
    assert se == pytest.approx(np.std(e ** 2, ddof=1) / np.sqrt(17), rel=1e-12)
    m2, _ = suly_mse(e, np.r_[np.ones(16), 0.0])
    assert m2 == pytest.approx(np.mean(e[:16] ** 2), rel=1e-12)


def test_hajtas_se_a_hajtasokbol():
    """X2b: K-szoros CV-nél az SE a hajtásonkénti MSE-k szórása / √K (ESL 244. o.)."""
    e = np.arange(1, 11, dtype=float) / 10
    h = np.repeat(np.arange(5), 2)
    _, se = hajtas_mse(e, None, h)
    reszek = [np.mean(e[h == f] ** 2) for f in range(5)]
    assert se == pytest.approx(np.std(reszek, ddof=1) / np.sqrt(5), rel=1e-12)


def test_takarekossagi_sorrend():
    """X2c: paraméteresek K szerint (egyenlőségnél családsorrend), a GP és az RBF utánuk."""
    j = [Jelolt("gp", None, n_param=5), Jelolt("colding", None, n_param=6), Jelolt("szakaszos", None, n_param=6),
         Jelolt("loglin", None, n_param=4), Jelolt("rbf", None, n_param=5)]
    assert [x.kod for x in sorted(j, key=takarekossagi_kulcs)] == ["loglin", "szakaszos", "colding", "gp", "rbf"]
    j2 = [Jelolt("colding", None, n_param=6), Jelolt("szakaszos", None, n_param=7)]
    assert [x.kod for x in sorted(j2, key=takarekossagi_kulcs)] == ["colding", "szakaszos"]


def _toreses_adat(n=40, seed=0):
    rng = np.random.default_rng(seed)
    vc = np.exp(rng.uniform(np.log(100), np.log(400), n))
    lnT = np.where(vc < 220, 12 - 1.6 * np.log(vc), 12 - 1.6 * np.log(220) - 4.0 * (np.log(vc) - np.log(220)))
    return vc, lnT + rng.normal(0, 0.08, n)


def test_szakaszos_bootstrap_sav():
    """X6b, Y3: a bootstrap-sáv véges, legalább a maradékszórás, és a töréspont közelében szélesebb, mint a
    töréspontot ismertnek vevő zárt képlet; a sikeres minták aránya jelentve."""
    vc, lnT = _toreses_adat()
    mod, loo, K = szakaszos.illeszt(lnT, np.log(vc)[:, None], ["vc"])
    assert mod.boot_arany is not None and mod.boot_arany >= 0.8 and np.all(np.isfinite(loo))
    v = {"vc": np.array([120.0, 220.0, 380.0])}
    s = mod.lnT_szoras(v)
    assert np.all(np.isfinite(s)) and np.all(s >= mod.s - 1e-12)
    zart, _, _ = szakaszos.illeszt(lnT, np.log(vc)[:, None], ["vc"], bootstrap=0)
    assert s[1] >= zart.lnT_szoras(v)[1] * 0.999


def test_szakaszos_bootstrap_determinisztikus():
    vc, lnT = _toreses_adat()
    a = szakaszos.illeszt(lnT, np.log(vc)[:, None], ["vc"], loo=False)[0].lnT_szoras({"vc": np.array([200.0])})
    b = szakaszos.illeszt(lnT, np.log(vc)[:, None], ["vc"], loo=False)[0].lnT_szoras({"vc": np.array([200.0])})
    assert np.array_equal(a, b)


def test_k_sz_kulcs_elfogadva():
    """Y5: a dolgozat jelölése szerinti „K_sz” kulcs is betölthető; a belső kulcs K_S."""
    d = gazdasagi_kulcsok({"gazdasagi": {"K_M": 132.69, "K_sz": 990.0, "t_cs": 2.0}})
    assert d["gazdasagi"]["K_S"] == 990.0 and "K_sz" not in d["gazdasagi"]
