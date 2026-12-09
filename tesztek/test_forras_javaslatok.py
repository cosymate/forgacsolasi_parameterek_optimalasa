"""PROGRAM-JAVASLATOK FORRÁSOK ALAPJÁN (Cowork, 2026-11-12; a felhasználó jóváhagyta): 1. szimbolikus képlet vs.
log-lineáris a félretett pontokon; 2. átlagos százalékos eltérés; 3. a szimbolikus regresszió stabilitása több seeddel;
4. bonyolultság–hiba ábra; 5. visszafejtés zajjal (La Cava et al. 2021); 7. óvatos optimum valószínűségként;
8. egzakt megoldó a szakaszos (konkáv) Taylor-modellre; 9. szűk adattartomány jelzése és tartománybővítő próba."""
import copy
import warnings

import numpy as np
import pytest

from forgacs_opt.eltartam import hozzaad, pont, uj_ponttabla
from forgacs_opt.feladatleiro import betolt
from forgacs_opt.folyamat import Gazdasagi, Gep
from forgacs_opt.kimenet import eredmeny, modell_info
from forgacs_opt.modellalkotas import modellt_epit, szakaszos
from forgacs_opt.modellalkotas import szimbolikus as sz
from forgacs_opt.modellalkotas.valasztas import Jelolt, szuk_tartomanyok
from forgacs_opt.muveletelem import Korlatadat, Szerszamadat, muveletelem
from forgacs_opt.optimum import OptFeladat, futtat_egy, log_konvex_feladat, optimalizal, z_valoszinusegbol
from forgacs_opt.peldak import pelda

warnings.simplefilter("ignore")
M = muveletelem("hosszesztergalas")
GEOM = {"D": 60.0, "L": 150.0, "ap": 2.5}
B0 = np.log(15.0) + 4.0 * np.log(375.0) + 1.6 * np.log(0.3)


def _igaz(nev, vc, f):
    l = B0 - 4.0 * np.log(vc) - 1.6 * np.log(f)
    return l - 2.5 * (np.log(vc) - np.log(300.0)) ** 2 if nev == "gorbult" else l


def _pontok(nev, n, zaj, seed):
    rng = np.random.default_rng(seed)
    vc = np.exp(rng.uniform(np.log(150), np.log(450), n))
    f = np.exp(rng.uniform(np.log(0.15), np.log(0.45), n))
    y = _igaz(nev, vc, f) + rng.normal(0, zaj, n)
    return hozzaad(uj_ponttabla(M.eltartam_valtozok), [pont({"vc": a, "f": b, "ap": 2.5}, float(np.exp(c)), "meres")
                                                      for a, b, c in zip(vc, f, y)])


# ---------------------------------------------------------------------- 2. átlagos százalékos eltérés
def test_atlagos_szazalekos_elteres():
    """Cukor–Jurković (2010, 6. o., (7)): S = (1/N)·Σ|T_mért − T_jósolt|/T_mért·100 %; e = ln T_mért − ln T_jósolt."""
    T_mert = np.array([10.0, 20.0, 40.0])
    T_jos = np.array([12.0, 15.0, 40.0])
    j = Jelolt("loglin", None, np.log(T_mert) - np.log(T_jos))
    s = j.stat()
    assert s["loo_atlag_pct"] == pytest.approx(100 * np.mean(np.abs(T_mert - T_jos) / T_mert))
    assert s["loo_median_pct"] == pytest.approx(20.0)


# ---------------------------------------------------------------------- 1., 3., 4. szimbolikus mód
@pytest.fixture(scope="module")
def hatvany_sz():
    return modellt_epit(_pontok("hatvany", 40, 0.15, 11), M, GEOM, mod="szimbolikus", seed=2)


@pytest.fixture(scope="module")
def gorbult_sz():
    return modellt_epit(_pontok("gorbult", 60, 0.10, 12), M, GEOM, mod="szimbolikus", seed=2)


def test_szimbolikus_vs_loglin_ajanlas(hatvany_sz, gorbult_sz):
    """Hatványfüggvényes igazságnál a szimbolikus képlet nem érdemben pontosabb → a log-lineáris az ajánlott (az
    optimálás azzal számol); görbült igazságnál a szimbolikus képlet érdemben jobb → az az ajánlott. Mindkét hiba
    (RMSE ln T-ben és átlagos % eltérés) kiírva, a döntés az egy-SE szabály szerint."""
    me = hatvany_sz
    assert me.valasztott == "loglin" and me.szimbolikus["ajanlott"] == "loglin"
    assert me.modell.tipus.startswith("log-lineáris") and me.modell.doboz
    assert any("nem érdemben pontosabb" in u and "átlagos eltérés" in u for u in me.uzenetek)
    o = me.szimbolikus["osszevetes"]
    assert set(o) >= {"szimbolikus", "loglin", "ajanlott"} and o["loglin"]["atlag_pct"] > 0
    me2 = gorbult_sz
    assert me2.valasztott == "szimbolikus" and me2.szimbolikus["ajanlott"] == "szimbolikus"
    s, l = (next(j for j in me2.jeloltek if j.kod == k).stat() for k in ("szimbolikus", "loglin"))
    assert l["loo_mse"] > s["loo_mse"] + s["loo_mse_se"]
    assert any("érdemben pontosabb" in u for u in me2.uzenetek)
    mi = modell_info(me2)                                              # JSON: a jelöltek átlagos % eltérése is
    assert all("loo_atlag_pct" in j for j in mi["jeloltek"]) and mi["szimbolikus"]["ajanlott"] == "szimbolikus"


def test_szimbolikus_stabilitas(hatvany_sz):
    """A keresés több seeddel: a hatványfüggvényes adaton a futások egyenértékű képletet adnak (stabil); a
    futások képletei és a tűrés a kimenetben."""
    stab = hatvany_sz.szimbolikus["stabilitas"]
    assert stab["futasok"] == 5 and len(stab["kepletek"]) == 5
    assert stab["stabil"] and stab["egyezo"] >= 4 and stab["tures"] > 0
    assert sz.alak(("+", ("c", 1.0), ("z", 0))) == sz.alak(("+", ("c", 2.5), ("z", 0)))


def test_szimbolikus_front_abra(gorbult_sz):
    from forgacs_opt.abrak_d import szimbolikus_front_abra
    fig = szimbolikus_front_abra(gorbult_sz)
    assert fig is not None
    assert all(j.get("tanito_rmse") is not None for j in gorbult_sz.szimbolikus["jeloltek"])
    import matplotlib.pyplot as plt
    plt.close(fig)


# ---------------------------------------------------------------------- 5. visszafejtés zajjal
@pytest.mark.parametrize("gamma", [0.0, 0.001, 0.01])
def test_zaj_visszafejtes(gamma):
    """La Cava et al. (2021): ismert képlet, a célváltozóhoz a jel RMS-ének γ-szorosa szórású zaj; kis zajnál a
    hatványfüggvényes képletet a program visszafejti (egy állandó eltéréstől eltekintve). A γ = 0,1 szint (σ(ln T) ≈ 0,3)
    eredménye a szimbolikus_zaj.py kimenetében (SZ-2)."""
    rng = np.random.default_rng(int(gamma * 1e4) + 1)
    vc = np.exp(rng.uniform(np.log(150), np.log(450), 50))
    f = np.exp(rng.uniform(np.log(0.15), np.log(0.45), 50))
    y = sz.zajos_cel(_igaz("hatvany", vc, f), gamma, rng)
    if gamma == 0:
        assert np.array_equal(y, _igaz("hatvany", vc, f))
    r = sz.illeszt(y, np.column_stack([np.log(vc), np.log(f)]), ["vc", "f"], seed=1, stabilitas=1)
    g = np.random.default_rng(9)
    minta = {"vc": np.exp(g.uniform(np.log(150), np.log(450), 2000)), "f": np.exp(g.uniform(np.log(0.15), np.log(0.45), 2000))}
    assert sz.visszafejtett(r.modell, lambda v: _igaz("hatvany", v["vc"], v["f"]), minta)


def test_zajos_cel_szorasa():
    rng = np.random.default_rng(0)
    y = np.full(200_000, 3.0)
    assert np.std(sz.zajos_cel(y, 0.1, rng) - y) == pytest.approx(0.3, rel=0.01)       # γ·RMS(y) = 0,1·3


# ---------------------------------------------------------------------- 7. óvatos optimum valószínűségként
def test_ovatos_valoszinuseg():
    d = copy.deepcopy(pelda("c45_katalogus"))
    d.setdefault("beallitasok", {}).update(ovatos=True, ovatos_valoszinuseg=0.95)
    fel, me, ref, mg, uz = betolt(d)
    assert fel.z == pytest.approx(1.644854, rel=1e-5) and z_valoszinusegbol(0.8413447) == pytest.approx(1.0, abs=1e-6)
    e = eredmeny(fel, mg, ref, erzekenyseg=False)
    assert e["ovatos_valoszinuseg"] == pytest.approx(0.95)
    o = e["optimumok"]["K_m"]
    assert o["T_ovatos"] == pytest.approx(np.exp(o["lnT"] - fel.z * o["lnT_szoras"]), rel=1e-9)
    assert o["T_ovatos"] < o["T"]
    d["beallitasok"]["ovatos_valoszinuseg"] = 1.2
    with pytest.raises(ValueError, match="valószínűsége 0,5 és 1 közé"):
        betolt(d)


# ---------------------------------------------------------------------- 8. egzakt megoldó a szakaszos modellre
def _szakaszos_fel(m1, m2, seed=3):
    rng = np.random.default_rng(seed)
    vc = np.exp(np.linspace(np.log(120), np.log(450), 18))
    lnT = np.where(vc < 250, np.log(40) - np.log(vc / 250) / m1, np.log(40) - np.log(vc / 250) / m2) + rng.normal(0, 0.03, 18)
    lnX = np.log(vc)[:, None]
    mod, _, _ = szakaszos.illeszt(lnT, lnX, ["vc"])
    mod.doboz = {"vc": (float(vc.min()), float(vc.max()))}
    fel = OptFeladat(M, GEOM, Gep(P_max=15.0, eta=1.0, n_min=50, n_max=4000, f_min=0.05, f_max=0.6),
                     Gazdasagi(132.69, 990.0, 2.0, 0.0), mod, Szerszamadat(r_eps=0.8, kappa_r=95.0),
                     Korlatadat(Ra_max=6.3), ervenyesseg="doboz", rogzitett={"f": 0.3})
    return fel, mod


def test_szakaszos_egzakt():
    """Ha a szakaszos modell a szakaszok minimuma (a meredekség a töréspontnál tovább csökken: m 0,5 → 0,2), a feladat
    log-konvex: az egzakt (epigráf-alakú) megoldó a cellás ráccsal egyező optimumot ad, és a portfólió ajánlja.
    Fordított esetben (m 0,2 → 0,5: a szakaszok maximuma) nem log-konvex – nincs egzakt megoldó."""
    fel, mod = _szakaszos_fel(0.5, 0.2)
    assert mod.log_konkav and all(c <= 0 for c in mod.c) and log_konvex_feladat(fel)
    # a darabok minimuma = a modell (konkáv eset)
    v = {"vc": np.exp(np.linspace(np.log(120), np.log(450), 50))}
    darabok = np.min([b0 + b["vc"] * np.log(v["vc"]) for b0, b in mod.darabok()], axis=0)
    assert np.allclose(darabok, mod.lnT(v), atol=1e-12)
    for cel in ("K_m", "t_m"):
        ex, ce = futtat_egy(fel, cel, "egzakt"), futtat_egy(fel, cel, "cellas")
        assert ex is not None and ex[cel] == pytest.approx(ce[cel], rel=1e-5)
        p = optimalizal(fel, cel)
        assert "egzakt" in p["eredmenyek"] and p["egyezes"] == "egyezik"
    fel2, mod2 = _szakaszos_fel(0.2, 0.5)
    assert not mod2.log_konkav and not log_konvex_feladat(fel2)
    p2 = optimalizal(fel2, "K_m")
    assert "egzakt" not in p2["eredmenyek"] and "szakaszok minimuma" in p2["nem_alkalmazhato"]["egzakt"]
    fel3 = copy.copy(fel)
    fel3.korlat = Korlatadat(Ra_max=6.3, T_max=60.0)                   # T ≤ T_max konkáv modellnél nem konvex
    assert not log_konvex_feladat(fel3)


# ---------------------------------------------------------------------- 9. szűk adattartomány
def test_szuk_tartomany():
    """Johansson et al. (2018, 200. o.): a tartományokat maximalizálni kell. Ha az előtolás csak 0,30–0,33 között
    változik (ln(max/min) < 0,3), a program jelzi, és a javasolt próbák között tartománybővítő beállítás is van."""
    assert szuk_tartomanyok({"f": np.array([0.30, 0.33]), "vc": np.array([200.0, 400.0])}) == {"f": (0.30, 0.33)}
    d = copy.deepcopy(pelda("c45_katalogus"))
    for i, p in enumerate(d["eltartam"]["pontok"]):
        p["f"] = 0.30 if i % 2 else 0.33
    fel, me, ref, mg, uz = betolt(d)
    assert any("f mért tartománya szűk" in u for u in uz)
    e = eredmeny(fel, mg, ref, erzekenyseg=False)
    bov = [p for p in e.get("javasolt_probak", []) if p.get("tartomanybovito") == "f"]
    assert bov and (bov[0]["f"] > 0.33 * 1.01 or bov[0]["f"] < 0.30 * 0.99)
    assert "szűk" in bov[0]["indok"]
