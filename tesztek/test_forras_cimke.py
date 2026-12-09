"""D5 (CLAUDE.md, 2026-11-24; S60): a pontforrás szabad, nem kötelező címke; a súly alapból 1. A forráscsoportok
szinteltérés-jelzése (S26) a címkék szerint fut, csak legalább két különböző, nem üres címkénél. A régi kódok
visszafelé kompatibilisek (súly nélkül a régi alapsúly)."""
import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.simplefilter("ignore")

from felulet.allapot import ponttabla, tabla_ertelmez                                   # noqa: E402
from forgacs_opt.eltartam.pontok import (alap_suly, forras_felirat, hozzaad, katalogus_bol, pont,   # noqa: E402
                                         uj_ponttabla)
from forgacs_opt.feladatleiro import betolt                                             # noqa: E402
from forgacs_opt.modellalkotas.valasztas import modellt_epit                            # noqa: E402
from forgacs_opt.muveletelem import muveletelem                                         # noqa: E402
from forgacs_opt.optimum import optimalizal                                             # noqa: E402
from forgacs_opt.peldak import pelda                                                    # noqa: E402

GEOM = {"D": 60.0, "L": 150.0, "ap": 2.5}


def test_szabad_cimke_es_alapsuly():
    assert pont({"vc": 200.0}, 10.0)["forras"] == "" and pont({"vc": 200.0}, 10.0)["suly"] == 1.0
    assert pont({"vc": 200.0}, 10.0, " saját gép, 2026 ")["forras"] == "saját gép, 2026"
    assert pont({"vc": 200.0}, 10.0, "bármi")["suly"] == 1.0
    # régi kód: súly nélkül 1 (a származtatott is – S43 MÓDOSÍTVA, 2026-11-27), felirata magyar
    assert alap_suly("katalogus-szarmaztatott") == 1.0 and alap_suly("uzem") == 1.0
    assert forras_felirat("uzem") == "üzemi" and forras_felirat("saját") == "saját" and forras_felirat(None) == ""
    k = katalogus_bol(300.0, 15.0, {"f": 0.3, "ap": 2.5}, {10: 1.11, 15: 1.0, 20: 0.93}, T_ertekek=[10, 20])
    assert [x["forras"] for x in k] == ["katalógus", "katalógus – származtatott", "katalógus – származtatott"]
    assert [x["suly"] for x in k] == [1.0, 1.0, 1.0]                                     # S43 MÓDOSÍTVA


def _pontok(cimkek, eltolas):
    """Ugyanazon Taylor-egyenes pontjai két csoportban; a második csoport éltartama `eltolas`-szorosa."""
    rng = np.random.default_rng(3)
    vc = np.exp(np.linspace(np.log(150), np.log(400), 16))
    lnT = np.log(30.0) - np.log(vc / 250.0) / 0.3 + rng.normal(0, 0.03, len(vc))
    ki = []
    for i, (v, l) in enumerate(zip(vc, lnT)):
        c = cimkek[i % 2]
        T = float(np.exp(l)) * (eltolas if i % 2 else 1.0)
        ki.append(pont({"vc": float(v), "f": 0.25 + 0.05 * (i % 3), "ap": 2.5}, T, c))
    return hozzaad(uj_ponttabla(("vc", "f", "ap")), ki)


def _szint_jelzes(me):
    return [u for u in me.uzenetek if "pontok szintje" in u]


def test_szinteltares_ket_cimkevel_jelez():
    me = modellt_epit(_pontok(("mérés", "üzemi"), 1.8), muveletelem("hosszesztergalas"), GEOM)
    j = _szint_jelzes(me)
    assert j and "címkéjű pontok szintje" in j[0] and "„mérés”" in "".join(j) and "„üzemi”" in "".join(j)


@pytest.mark.parametrize("cimkek", [("mérés", "mérés"), ("", ""), ("mérés", "")])
def test_szinteltares_egy_cimkevel_vagy_cimke_nelkul_nem_jelez(cimkek):
    """Egy címke, címke nélkül, vagy egy címke + üres: nincs csoport-összevetés (az üres címke nem csoport)."""
    me = modellt_epit(_pontok(cimkek, 1.8), muveletelem("hosszesztergalas"), GEOM)
    assert not _szint_jelzes(me)


def test_regi_kodok_azonos_eredmeny_es_felulet_oda_vissza():
    """A régi kódú feladat (üzemi minta: katalogus + uzem) ugyanazt adja, mint ugyanez magyar címkékkel; a felületi tábla
    a régi kódot magyar felirattal mutatja, és a súlyt megőrzi (súly nélkül 1 – S43 MÓDOSÍTVA)."""
    d = pelda("uzemi_minta")
    d2 = copy.deepcopy(d)
    for p in d2["eltartam"]["pontok"]:
        p["forras"] = forras_felirat(p.get("forras"))
    e = []
    for dd in (d, d2):
        fel, me, *_ = betolt(dd)
        p = optimalizal(fel, "K_m", "auto")
        e.append((me.valasztott, p["eredmenyek"][p["ajanlott"]]["K_m"], len(_szint_jelzes(me))))
    assert e[0][0] == e[1][0] and e[0][1] == pytest.approx(e[1][1], rel=1e-12) and e[0][2] == e[1][2]
    regi = [{"vc": 300.0, "f": 0.3, "ap": 2.5, "T": 20.0, "forras": "katalogus-szarmaztatott"},
            {"vc": 250.0, "f": 0.3, "ap": 2.5, "T": 30.0, "forras": "uzem", "suly": 2.0}]
    df = ponttabla(regi, ("vc", "f", "ap"))
    assert list(df["forras"]) == ["katalógus – származtatott", "üzemi"] and list(df["suly"]) == ["1", "2"]
    vissza = tabla_ertelmez(df, ("vc", "f", "ap"))["pontok"]
    assert [p["suly"] for p in vissza] == [1.0, 2.0]


def test_szabad_cimke_a_felulet_tablajaban():
    import pandas as pd
    df = pd.DataFrame([{"vc": "300", "f": "0,3", "ap": "2,5", "eltartam": "20", "forras": "  2. gép  ", "suly": ""},
                       {"vc": "250", "f": "0,3", "ap": "2,5", "eltartam": "30", "forras": "", "suly": ""}])
    pp = tabla_ertelmez(df, ("vc", "f", "ap"))["pontok"]
    assert [p["forras"] for p in pp] == ["2. gép", ""] and [p["suly"] for p in pp] == [1.0, 1.0]
