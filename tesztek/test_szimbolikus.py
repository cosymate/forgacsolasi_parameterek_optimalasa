"""Szabad szimbolikus regresszió (SZ-TERV, 2026-11-06): a képletkeresés, a rangsor (kereszt-validált hiba, egy-SE
szabály), a hihetőségi szűrés, a program-alak helyessége, a pontszám-kapu, a feladatleíró és a felület."""
import copy
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from felulet.allapot import betoltheto
from forgacs_opt.eltartam import KepletModell, hozzaad, pont, uj_ponttabla
from forgacs_opt.feladatleiro import betolt
from forgacs_opt.kepletatalakito import feldolgoz
from forgacs_opt.kepletertelmezo import Keplet
from forgacs_opt.kimenet import eredmeny
from forgacs_opt.modellalkotas import modellt_epit
from forgacs_opt.modellalkotas import szimbolikus as sz
from forgacs_opt.muveletelem import Szerszamadat, muveletelem
from forgacs_opt.peldak import pelda

APP = str(Path(__file__).resolve().parents[1] / "felulet" / "app.py")
B0 = np.log(15.0) + 4.0 * np.log(375.0) + 1.6 * np.log(0.3)


def _igaz(nev, vc, f):
    l = B0 - 4.0 * np.log(vc) - 1.6 * np.log(f)
    if nev == "gorbult":
        l = l - 2.5 * (np.log(vc) - np.log(300.0)) ** 2
    return l


def _adat(nev, n, zaj=0.15, seed=None):
    rng = np.random.default_rng(n if seed is None else seed)
    vc = np.exp(rng.uniform(np.log(150), np.log(450), n))
    f = np.exp(rng.uniform(np.log(0.15), np.log(0.45), n))
    return vc, f, _igaz(nev, vc, f) + rng.normal(0, zaj, n)


def _racs_hiba(modell, nev):
    g = np.random.default_rng(5)
    V, F = np.exp(g.uniform(np.log(150), np.log(450), 3000)), np.exp(g.uniform(np.log(0.15), np.log(0.45), 3000))
    return float(np.sqrt(np.mean((np.asarray(modell.lnT({"vc": V, "f": F})) - _igaz(nev, V, F)) ** 2)))


def _loglin_hiba(vc, f, y, nev):
    X = np.column_stack([np.ones(len(y)), np.log(vc), np.log(f)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    from forgacs_opt.eltartam.modell import LoglinModell
    return _racs_hiba(LoglinModell(b[0], {"vc": b[1], "f": b[2]}), nev)


@pytest.fixture(scope="module")
def hatvany60():
    vc, f, y = _adat("hatvany", 60)
    return vc, f, y, sz.illeszt(y, np.column_stack([np.log(vc), np.log(f)]), ["vc", "f"], seed=1)


@pytest.fixture(scope="module")
def gorbult60():
    vc, f, y = _adat("gorbult", 60)
    return vc, f, y, sz.illeszt(y, np.column_stack([np.log(vc), np.log(f)]), ["vc", "f"], seed=1)


def test_hatvanyfuggvenyes_igazsagnal_a_taylor_alak(hatvany60):
    """Ha a pontok hatványfüggvényt követnek, a szimbolikus keresés a Taylor-alakot adja vissza (vagy azzal egyenértékű
    pontosságút): a valódi összefüggéstől mért hiba a log-lineáris illesztésével egyezik."""
    vc, f, y, r = hatvany60
    assert _racs_hiba(r.modell, "hatvany") <= 1.15 * _loglin_hiba(vc, f, y, "hatvany") + 1e-3
    assert r.taylor_nyert


def test_gorbult_igazsagnal_jobb_a_taylornal(gorbult60):
    """Nem hatványfüggvényes (Colding-szerűen görbült) igazságnál a szimbolikus képlet lényegesen pontosabb."""
    vc, f, y, r = gorbult60
    assert _racs_hiba(r.modell, "gorbult") < 0.6 * _loglin_hiba(vc, f, y, "gorbult")
    assert not r.taylor_nyert


def test_rangsor_egy_se_szaballyal(gorbult60):
    """A választott méret: a legkisebb kereszt-validált hibától egy standard hibán belüli legkisebb méret; a választott
    képlet legfeljebb ekkora, és hihető."""
    _, _, _, r = gorbult60
    g = r.hiba_gorbe
    s_min = min(g, key=lambda s: g[s][0])
    assert r.meret_valasztott == min(s for s in g if g[s][0] <= g[s_min][0] + g[s_min][1])
    val = next(j for j in r.jeloltek if j["valasztott"])
    assert val["meret"] <= r.meret_valasztott and val["hiheto"]
    assert np.all(np.isfinite(r.cv_maradek)) and r.modell.s == pytest.approx(np.sqrt(np.mean(r.cv_maradek ** 2)))


def test_valasztott_kepletnel_T_csokken_a_vc_vel(gorbult60):
    vc, f, _, r = gorbult60
    g = np.random.default_rng(2)
    V, F = np.exp(g.uniform(np.log(vc.min()), np.log(vc.max()), 500)), np.exp(g.uniform(np.log(f.min()), np.log(f.max()), 500))
    l1, l2 = r.modell.lnT({"vc": V, "f": F}), r.modell.lnT({"vc": V * 1.01, "f": F})
    assert np.all(np.isfinite(l1)) and np.mean(l2 > l1) <= 0.05


def test_program_alak_egyezik_es_atveheto(gorbult60):
    """A modell a program-alakot értékeli ki (= „Saját képlet”); a képletszerkesztő ugyanígy értelmezi (átvétel)."""
    vc, f, _, r = gorbult60
    Z = [np.log(vc / float(np.exp(np.mean(np.log(vc))).__format__(".3g"))),
         np.log(f / float(np.exp(np.mean(np.log(f))).__format__(".3g")))]
    with np.errstate(all="ignore"):
        kozvetlen = r.a + r.b * np.broadcast_to(sz.ert(r.fa, Z, [np.exp(z) for z in Z]), vc.shape)
    assert np.allclose(r.modell.lnT({"vc": vc, "f": f}), kozvetlen, rtol=1e-8, atol=1e-8)
    fd = feldolgoz(r.modell.szovegek["program"], ("vc", "f", "ap"), {}, {})
    assert not fd["hiba"] and not fd["hianyzo"]
    k = KepletModell(fd["vegleges"], ("vc", "f", "ap"))
    assert np.allclose(k.lnT({"vc": vc, "f": f, "ap": 2.5}), kozvetlen, rtol=1e-8, atol=1e-8)


def test_veletlen_fak_program_alakja_helyes():
    """200 véletlen kifejezésfa: a program-alak a biztonságos értelmezőn át ugyanazt adja, mint a fa (ahol értelmezett)."""
    rng = np.random.default_rng(0)
    vc, f = np.array([200.0, 300.0, 410.0]), np.array([0.2, 0.31, 0.44])
    kozep = [300.0, 0.3]
    Z = [np.log(vc / kozep[0]), np.log(f / kozep[1])]
    U = [np.exp(z) for z in Z]
    for _ in range(200):
        fa = sz._veletlen(rng, 5, 2, teljes=bool(rng.integers(2)))
        with np.errstate(all="ignore"):
            v = np.broadcast_to(np.asarray(sz.ert(fa, Z, U), float), vc.shape)
        k = Keplet("T = " + sz._program(fa, ["vc", "f"], kozep), ("vc", "f"))
        with np.errstate(all="ignore"):
            w = np.broadcast_to(np.asarray(k(**{x: {"vc": vc, "f": f}[x] for x in k.hasznalt}), float), vc.shape)
        jo = np.isfinite(v) & (np.abs(v) < 1e8)
        assert np.allclose(w[jo], v[jo], rtol=1e-9, atol=1e-9)


def test_egyszerusites():
    x = ("z", 0)
    assert sz.egyszerusit(("+", x, x)) == ("*", ("c", 2.0), x)
    assert sz.egyszerusit(("*", ("c", 2.0), ("c", 3.0))) == ("c", 6.0)
    assert sz.egyszerusit(("-", x, ("c", -0.5))) == ("+", x, ("c", 0.5))
    assert sz.egyszerusit(("*", ("c", 1.0), ("+", x, ("c", 0.0)))) == x


def test_determinisztikus_seeddel():
    vc, f, y = _adat("gorbult", 25, seed=3)
    X = np.column_stack([np.log(vc), np.log(f)])
    a, b = sz.illeszt(y, X, ["vc", "f"], seed=4), sz.illeszt(y, X, ["vc", "f"], seed=4)
    assert a.modell.szovegek["program"] == b.modell.szovegek["program"]


def test_pontszam_kapu():
    vc, f, y = _adat("hatvany", 15)
    t = hozzaad(uj_ponttabla(("vc", "f", "ap")), [pont({"vc": a, "f": b, "ap": 2.5}, float(np.exp(c)), "meres")
                                                   for a, b, c in zip(vc, f, y)])
    with pytest.raises(ValueError, match="legalább 20 érvényes pont kell \\(most 15\\)"):
        modellt_epit(t, muveletelem("hosszesztergalas"), {"D": 60, "L": 150, "ap": 2.5}, mod="szimbolikus")
    with pytest.raises(ValueError, match="Ismeretlen modellalkotási mód"):
        modellt_epit(t, muveletelem("hosszesztergalas"), {"D": 60, "L": 150, "ap": 2.5}, mod="valami")


def test_feladatleiro_vegig_m03():
    """A 22 mért C45E-pont (Johansson et al. 2018) szimbolikus módban: modell, optimum, döntési sáv; az alapmód
    jelöltjei ugyanazokkal a hajtásokkal összevetve."""
    d = copy.deepcopy(pelda("m03_pontok"))
    d["eltartam"]["modellalkotas"] = "szimbolikus"
    fel, me, ref, mg, uz = betolt(d)
    assert me.szimbolikus["meret"] >= 1
    kodok = [j.kod for j in me.jeloltek]
    assert kodok[0] == "szimbolikus" and {"loglin", "colding"} <= set(kodok)      # a példában van he-képlet
    assert all(np.isfinite(j.stat()["loo_rmse"]) for j in me.jeloltek)
    e = eredmeny(fel, mg, ref, erzekenyseg=False)
    assert e["optimumok"]["K_m"] is not None and e["dontesi_sav"] is not None
    # javaslat 1 (2026-11-12): a 22 zajos ponton a képlet nem érdemben pontosabb a log-lineárisnál → az az ajánlott
    assert me.valasztott == me.szimbolikus["ajanlott"] == "loglin"
    assert "log-lineáris" in e["eltartam_modell"].lower() or "taylor" in e["eltartam_modell"].lower()


def _at(fd, lepes):
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.session_state["feladat"] = fd
    at.session_state["lepes"] = lepes
    at.session_state["v"] = 99
    at.run()
    assert not at.exception, at.exception
    return at


def test_felulet_gomb_kevés_pontnal_tiltott():
    at = _at(betoltheto(copy.deepcopy(pelda("c45_katalogus"))), "eltartam")       # 9 pont
    assert at.button(key="ma_szimb").disabled
    assert any("Legalább 20 érvényes pont kell (most 9)" in c.value for c in at.caption)


def test_felulet_szimbolikus_mod_es_atvetel():
    at = _at(betoltheto(copy.deepcopy(pelda("m03_pontok"))), "eltartam")          # 22 pont
    assert not at.button(key="ma_szimb").disabled
    at.button(key="ma_szimb").click().run()
    assert not at.exception, at.exception
    assert at.session_state["feladat"]["eltartam"]["modellalkotas"] == "szimbolikus"
    assert any("szimbolikus regresszióval képletet alkottam" in s.value for s in at.success)
    assert at.latex and r"\ln T =" in at.latex[0].value and "{,}" in at.latex[0].value
    assert not at.button(key="tovabb_eltartam").disabled
    at.button(key="szimb_atvetel").click().run()
    assert not at.exception, at.exception
    el = at.session_state["feladat"]["eltartam"]
    assert el["mod"] == "keplet" and el["keplet"].startswith("T = exp(") and el["doboz"]["vc"] == [150.0, 490.0]
    assert not at.button(key="tovabb_eltartam").disabled
