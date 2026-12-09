"""Integrációs hibakeresés (2026-11-12): az új funkciók (javaslatok 1–9) és a régi részek együttműködése –
a megtalált hibák regressziós tesztjei."""
import copy
import warnings

import numpy as np
import pytest

from felulet.allapot import betoltheto, eltartam_tiszta, korlat_ismeretlen_nevek, tisztit
from felulet.komponensek.kotelezo import hibak
from forgacs_opt.feladatleiro import betolt
from forgacs_opt.kimenet import eredmeny
from forgacs_opt.optimum import log_konvex_feladat, optimalizal
from forgacs_opt.peldak import pelda

warnings.simplefilter("ignore")


def test_egzakt_kerve_nem_log_konvex_feladaton():
    """Kifejezetten kért egzakt megoldó nem log-konvex feladaton (itt Colding-modell): nem fut (az SLSQP csak helyi
    optimumot adna, és az indoklás globálisnak nevezné), helyette GA + PSO + cellás rács, az indoklás megmondja, miért."""
    d = tisztit(betoltheto(pelda("m03_pontok")))
    d["beallitasok"]["megoldo"] = "egzakt"
    fel, *_ = betolt(d)
    assert not log_konvex_feladat(fel)
    p = optimalizal(fel, "K_m", "egzakt")
    assert "egzakt" not in p["eredmenyek"] and {"ga", "pso"} <= set(p["eredmenyek"])
    assert p["ajanlott"] != "egzakt" and "nem alkalmazható" in p["indoklas"]


def test_egzakt_kerve_log_konvex_feladaton_marad():
    fel, *_ = betolt(tisztit(betoltheto(pelda("c45_katalogus"))))
    p = optimalizal(fel, "K_m", "egzakt")
    assert list(p["eredmenyek"]) == ["egzakt"] and p["ajanlott"] == "egzakt"


def test_ovatos_szoras_nelkuli_modellnel():
    """Saját képletnél nincs ln T-szórás: az óvatos kapcsoló nem zárja ki az egzakt megoldót, az eredmény a középértékkel
    egyezik, és a program jelzi, hogy az óvatosság itt hatástalan."""
    d = tisztit(betoltheto(pelda("m03_keplet")))
    fel0, _, ref, mg, _ = betolt(copy.deepcopy(d))
    d["beallitasok"].update(ovatos=True, ovatos_valoszinuseg=0.9)
    fel, _, ref, mg, _ = betolt(d)
    assert log_konvex_feladat(fel) == log_konvex_feladat(fel0)
    e0, e = eredmeny(fel0, mg, ref, erzekenyseg=False), eredmeny(fel, mg, ref, erzekenyseg=False)
    assert e["optimumok"]["K_m"]["K_m"] == pytest.approx(e0["optimumok"]["K_m"]["K_m"], rel=1e-9)
    assert any("nincs hatása" in f for f in e["figyelmeztetesek"])


def test_ovatos_50_szazalek_egzakt_marad():
    """p = 50 % → z = 0: az óvatos optimum a modell középértéke, a feladat log-konvex marad (egzakt megoldó fut)."""
    d = tisztit(betoltheto(pelda("c45_katalogus")))
    d["beallitasok"].update(ovatos=True, ovatos_valoszinuseg=0.5)
    fel, *_ = betolt(d)
    assert fel.z == pytest.approx(0.0, abs=1e-12) and log_konvex_feladat(fel)


def test_csak_eredeti_keplet_s7b():
    """S7b: ha a feladatban csak a beírt (eredeti) képlet van meg, a számítás a feldolgozott alakot maga állítja elő."""
    fd = betoltheto(pelda("m03_keplet"))
    fel0, *_ = betolt(tisztit(copy.deepcopy(fd)))
    fd["eltartam"]["keplet"] = None
    assert eltartam_tiszta(fd)["keplet"]
    fel, *_ = betolt(tisztit(fd))
    v = {"vc": np.array([200.0, 350.0]), "f": np.array([0.2, 0.4]), "ap": np.array([2.5, 2.5])}
    assert np.allclose(fel.eltartam.lnT(v), fel0.eltartam.lnT(v), rtol=1e-12)


def test_T_a_korlatkepletben():
    """A korlátképletben szereplő T (éltartam) nem „hiányzó érték”, hanem célzott hiba: az éltartamra az
    éltartam-tartomány való."""
    fd = betoltheto(pelda("c45_katalogus"))
    fd["geometria"].setdefault("korlat_kepletek", []).append({"nev": "éltartam", "keplet": "T", "min": 10.0})
    assert "T" not in korlat_ismeretlen_nevek(fd)
    assert any("nem szerepelhet az éltartam (T)" in h for h in hibak(fd, "munkadarab"))
