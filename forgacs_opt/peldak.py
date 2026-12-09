"""Példafeladatok (D-terv D.7 „Példa betöltése”, D.10 validáció) – feladatleíró szótárak; `ment_mind()` a peldak/
mappába is kiírja őket (a parancssorhoz).

    c45_katalogus      VALÓS gyártói adat (D.12/7): Seco C45E-pontok (15 min) + Sandvik-korrekcióval származtatott pontok
    m03_keplet         M03 kiterjesztett Taylor-állandói képletként (Johansson et al. 2018 adatsorából illesztve)
    m03_pontok         ugyanaz az eset a 22 mért pontból (D.10/1: képlet vs pontok)
    uzemi_minta        katalógus + üzemi (darab/él) pontok – KITALÁLT számokkal, szemléltetés (D.10/3)
    homlokmaras_minta  homlokmarás kiterjesztett Taylorral – KITALÁLT állandók, szemléltetés
    furas_minta        fúrás – KITALÁLT állandók, szemléltetés; a vc-ablak a CoroDrill 460 adatlapjáról (S5)
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

GAZD = {"K_M": 132.69, "K_S": 990.0, "t_cs": 2.0, "t_mell": 2.0}
GEP_25 = {"P_max": 25.0, "eta": 0.8, "n_min": 50, "n_max": 4000, "f_min": 0.05, "f_max": 0.6, "M_max": 200.0}
GEP_15 = {"P_max": 15.0, "eta": 1.0, "n_min": 50, "n_max": 4000, "f_min": 0.05, "f_max": 0.6}


def c45_katalogus():
    from .eltartam.gyartoi import Gyartoi
    pontok = [{**{k: p[k] for k in ("vc", "f", "ap", "T", "forras", "eredeti", "suly", "megjegyzes")}}
              for p in Gyartoi().c45_pontok()]
    return {"verzio": 1, "nev": "C45-katalógus (valós gyártói adat)",
            "leiras": "Seco Turning 2026.2, 107. o. (105): CNMG120408-M3, TP2501, ap 2,5 mm, 15 min-es vc-ajánlások "
                      "+ a Sandvik-féle éltartam-korrekcióval származtatott pontok (feltevés). D.12/7 validációs eset.",
            "muveletelem": "hosszesztergalas", "geometria": {"D": 60.0, "L": 150.0, "ap": 2.5}, "gep": GEP_15,
            "szerszam": {"r_eps": 0.8, "kappa_r": 95.0, "kc11": 2000.0, "mc": 0.15, "f_min": 0.12, "f_max": 0.6,
                         "ap_min": 0.2, "ap_max": 4.0, "ablak_forras": "Seco S6 113. o. (111): -M3 forgácstörő"},
            "korlatok": {"Ra_max": 6.3}, "gazdasagi": GAZD,
            "eltartam": {"mod": "pontok", "pontok": pontok, "modell": "auto"},
            "referencia": {"vc": 375.0, "f": 0.3},
            "beallitasok": {"seed": 1, "megoldo": "auto", "ervenyesseg": "doboz", "ovatos": False}}


def _m03_alap():
    return {"verzio": 1, "muveletelem": "hosszesztergalas", "geometria": {"D": 80.0, "L": 200.0, "ap": 2.5},
            # γ0 ismeretlen → 0 (Á3-TERV, 2026-11-28; a felhasználó döntése): a korábbi +7° a Machining Doctor (F14,
            # másodlagos webforrás) ajánlása volt, nem a Johansson-cikk adata; 0 a biztonságos oldal (nagyobb
            # teljesítményigény). A homlokszög-szorzó képlete: Sandvik 2017, H 84.
            "gep": GEP_25, "szerszam": {"r_eps": 0.8, "kappa_r": 95.0, "kc11": 1500.0, "mc": 0.22, "gamma": 0.0,
                                        "gamma_ref": 0.0},
            "korlatok": {"Ra_max": 6.3}, "gazdasagi": GAZD,
            "beallitasok": {"seed": 1, "megoldo": "auto", "ervenyesseg": "doboz", "ovatos": False}}


def m03_keplet():
    d = _m03_alap()
    d.update(nev="M03 képletként (kiterjesztett Taylor)",
             leiras="C45E + Seco bevonatos keményfém (Johansson et al. 2018, 22 pont); ln T-re illesztett állandók.",
             eltartam={"mod": "csalad", "csalad": "kiterjesztett_taylor",
                       "parameterek": {"Cv": 422.03, "m": 0.2876, "yv": 0.5987, "xv": 0.2185},
                       "doboz": {"vc": [150, 490], "f": [0.15, 0.5], "ap": [1.5, 3.5]}})
    return d


def m03_pontok():
    import pandas as pd
    k = pd.read_excel("adat/adatbazis_kitoltve.xlsx", sheet_name="Kiserletek")
    k = k[k["Parositas_ID"] == "P04"].dropna(subset=["vc_m_min", "f_mm_ford", "ap_mm", "T_min"])
    d = _m03_alap()
    d.update(nev="M03 a 22 mért pontból", leiras="Johansson et al. (2018) 1. táblázat – ugyanaz az eset pontokként.",
             eltartam={"mod": "pontok", "modell": "auto", "pontok": [
                 {"vc": float(r.vc_m_min), "f": float(r.f_mm_ford), "ap": float(r.ap_mm), "T": float(r.T_min),
                  "forras": "irodalom", "eredeti": "Johansson et al. 2018, 1. táblázat"} for r in k.itertuples()]})
    return d


def uzemi_minta():
    szorzo = {10: 1.10, 15: 1.00, 20: 0.95, 30: 0.87, 45: 0.80, 60: 0.75}        # KITALÁLT katalógus-szorzók
    pontok = [{"vc": 260.0 * k, "f": 0.25, "ap": 2.0, "T": float(T), "forras": "katalogus",
               "eredeti": f"260 × {k:.2f} @ {T} min (KITALÁLT katalógus)".replace(".", ","), "suly": 1.0}
              for T, k in szorzo.items()]
    pontok += [{"vc": 230.0, "f": 0.35, "ap": 2.0, "N": 30, "forras": "uzem"},
               {"vc": 200.0, "f": 0.35, "ap": 2.0, "N": 52, "forras": "uzem"}]
    return {"verzio": 1, "nev": "Katalógus + üzemi pontok (KITALÁLT számok)",
            "leiras": "Szemléltető mintafeladat: 6 (kitalált) katalóguspont f = 0,25-nél + 2 üzemi pont f = 0,35-nél "
                      "(30 és 52 db/él). A darab/él → T átváltást a program végzi (T = N · t_g).",
            "muveletelem": "hosszesztergalas", "geometria": {"D": 60.0, "L": 150.0, "ap": 2.0}, "gep": GEP_15,
            "szerszam": {"r_eps": 0.8, "kappa_r": 95.0, "kc11": 1500.0, "mc": 0.25},
            "korlatok": {"Ra_max": 6.3}, "gazdasagi": GAZD,
            "eltartam": {"mod": "pontok", "modell": "auto", "pontok": pontok},
            "referencia": {"vc": 260.0, "f": 0.25},
            "beallitasok": {"seed": 1, "megoldo": "auto", "ervenyesseg": "jelzes", "ovatos": False}}


def homlokmaras_minta():
    return {"verzio": 1, "nev": "Homlokmarás (KITALÁLT állandók)",
            "leiras": "Szemléltetés: kiterjesztett Taylor fz-vel (T = 15 min vc = 250, fz = 0,15-nél); Kienzle a Sandvik "
                      "Rotating tools (S4, 226. o.) P1.2 sorából (1600; 0,25).",
            "muveletelem": "homlokmaras",
            "geometria": {"L": 300.0, "D_c": 80.0, "z": 6, "ae": 60.0, "ap": 2.0}, "gep": GEP_15,
            "szerszam": {"kappa_r": 90.0, "kc11": 1600.0, "mc": 0.25, "f_min": 0.08, "f_max": 0.3},
            "korlatok": {}, "gazdasagi": GAZD,
            "eltartam": {"mod": "csalad", "csalad": "kiterjesztett_taylor",
                         "parameterek": {"Cv": 230.3, "m": 0.25, "yv": 0.4},
                         "doboz": {"vc": [150, 400], "fz": [0.08, 0.3]}},
            "referencia": {"vc": 250.0, "fz": 0.15},
            "beallitasok": {"seed": 1, "megoldo": "auto", "ervenyesseg": "doboz", "ovatos": False}}


def furas_minta():
    return {"verzio": 1, "nev": "Fúrás (KITALÁLT állandók)",
            "leiras": "Szemléltetés: kiterjesztett Taylor (T = 20 min vc = 110, f = 0,2-nél); a vc-ablak a CoroDrill 460 "
                      "adatlapjáról (S5: 88–132 m/min, P1.2).",
            "muveletelem": "furas", "geometria": {"d": 10.0, "L": 30.0},
            "gep": {**GEP_15, "n_max": 8000},
            "szerszam": {"kappa_r": 70.0, "kc11": 1600.0, "mc": 0.25, "f_min": 0.1, "f_max": 0.35, "vc_min": 88.0,
                         "vc_max": 132.0, "ablak_forras": "Sandvik CoroDrill 460 Cutting data (S5), 1. o."},
            "korlatok": {}, "gazdasagi": {**GAZD, "K_S": 4500.0},
            "eltartam": {"mod": "csalad", "csalad": "kiterjesztett_taylor",
                         "parameterek": {"Cv": 110 * 20 ** 0.2 * 0.2 ** 0.5, "m": 0.2, "yv": 0.5},
                         "doboz": {"vc": [88, 132], "f": [0.1, 0.35]}},
            "referencia": {"vc": 110.0, "f": 0.2},
            "beallitasok": {"seed": 1, "megoldo": "auto", "ervenyesseg": "doboz", "ovatos": False}}


PELDAK = {"c45_katalogus": c45_katalogus, "m03_keplet": m03_keplet, "m03_pontok": m03_pontok,
          "uzemi_minta": uzemi_minta, "homlokmaras_minta": homlokmaras_minta, "furas_minta": furas_minta}


def munkadarab_minta():
    """D7 szemléltetés: egy munkadarab három műveletelemmel (homlokmarás + fúrás + esztergálás), darabszintű mellékidővel."""
    return {"verzio": 1, "nev": "Munkadarab: homlokmarás + fúrás + esztergálás (szemléltetés)",
            "munkadarab": {"t_mell": 3.0, "K_M": GAZD["K_M"]},
            "muveletelemek": [homlokmaras_minta(), furas_minta(), c45_katalogus()]}


def pelda(nev: str) -> dict:
    return copy.deepcopy(PELDAK[nev]())


def ment_mind(mappa="peldak"):
    Path(mappa).mkdir(exist_ok=True)
    for nev in PELDAK:
        (Path(mappa) / f"{nev}.json").write_text(json.dumps(pelda(nev), ensure_ascii=False, indent=1), encoding="utf-8")
    (Path(mappa) / "munkadarab_minta.json").write_text(json.dumps(munkadarab_minta(), ensure_ascii=False, indent=1),
                                                      encoding="utf-8")


if __name__ == "__main__":
    ment_mind()
