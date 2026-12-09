"""Az eredmény összeállítása (D-terv D.6, D5): optimumok mindkét célfüggvényre, összevetés a felhasználó referencia-
beállításával (hatékonyságnövelés, kiírás 8. pont), gazdasági ±-érzékenység, figyelmeztetések, JSON.

Gazdasági érzékenység: K_M, K_S, t_cs külön-külön ×0,7 és ×1,3 → új költségoptimum; VESZTESÉG = mennyivel drágább az
alap-optimum a megváltozott gazdasági adatokkal, mint az új optimum (a „megbánás” – a döntés robusztussága).
Elméleti várakozás: az optimum helyét csak a K_S/K_M arány és t_cs mozgatja (T_E = (1/m − 1)(t_cs + K_S/K_M)).
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Dict, Optional

import numpy as np

from .optimum import CELLAS_MAX, OptFeladat, optimalizal, pont, valtozoszam_figyelmeztetes

CELOK = ("K_m", "t_m")
CEL_NEV = {"K_m": "legkisebb költség", "t_m": "legkisebb idő"}


def gazdasagi_erzekenyseg(fel: OptFeladat, alap_x: Dict, megoldo: str = "auto", szorzok=(0.7, 1.3)):
    """±30 %: SAJÁT (a hazai becslés bizonytalansága); hasonló nagyságú változtatással szemléltet a Sandvik Coromant (2017)
    Training handbook, H 68–69. o. (szerszámár −30 %, éltartam +50 %, forgácsolási adatok +20 %)."""
    sorok = []
    alap = pont(fel, alap_x, "K_m")
    from .optimum import fo_nev
    v0 = fo_nev(fel)                                              # D4: a fő változó (alapból vc)
    v0 = v0 if v0 in alap_x else next(iter(alap_x))
    for mezo, nev in (("K_M", "gép + kezelő költsége K_M"), ("K_S", "élköltség K_sz"), ("t_cs", "szerszámcsere-idő t_cs")):
        for s in szorzok:
            f2 = replace(fel, gazd=replace(fel.gazd, **{mezo: getattr(fel.gazd, mezo) * s}))
            r = optimalizal(f2, "K_m", ("egzakt" if _egzakt_ok(f2) else "pso") if megoldo == "auto" else megoldo)
            e = r["eredmenyek"].get(r["ajanlott"]) if r["ajanlott"] else None
            if e is None:
                sorok.append({"tenyezo": nev, "szorzo": s, "megoldas": False})
                continue
            a2 = pont(f2, alap_x, "K_m")
            sorok.append({"tenyezo": nev, "szorzo": s, "megoldas": True, v0: e[v0],
                          f"d_{v0}_pct": 100 * (e[v0] / alap[v0] - 1), "K_m": e["K_m"],
                          "veszteseg_pct": 100 * (a2["K_m"] / e["K_m"] - 1)})
    return sorok


Z95 = 1.96          # a 95%-os sáv (burkoló görbék), normális közelítés – ISO 3685:1993, F.7 táblázat, 44. o. (a 95 %-os
#                     t-érték határértéke végtelen szabadsági foknál: 1,960); ESL 264. o. (S10)


def dontesi_sav(fel: OptFeladat, optimumok: Dict, z: float = Z95) -> Optional[Dict]:
    """R-terv R3 (konzultáció: „két burkoló görbe → sáv”): az optimum az éltartam-modell alsó (óvatos, T = e^(μ − z·σ))
    és felső (optimista, T = e^(μ + z·σ)) 95%-os burkolójával is. A középső (a modell várható értéke) a fő eredmény;
    a három közti különbség a döntés kockázata. Csak szórást adó modellnél (log-lineáris, szakaszos, Gauss-folyamat,
    szimbolikus – ez utóbbinál állandó σ); a Colding-, az RBF- és a képletes modellnél None, akkor is, ha pontokból
    készült (Á3, 2026-11-28: a feltétel a szórás, nem a pontokból készülés). Óvatos optimumnál a hívó nem számolja."""
    from .optimum import futtat_egy
    o = optimumok.get("K_m")
    if not o:
        return None
    m = fel.muveletelem
    g = m.geometria(fel.geometria)
    x = {v.nev: o[v.nev] for v in m.valtozok}
    if fel.eltartam.lnT_szoras(m.eltartam_bemenet(x, g, fel.szerszam)) is None:
        return None
    ki = {"z": z, "sorok": []}
    for nev, zz in (("alsó burkoló (óvatos)", z), ("modell (középső)", None), ("felső burkoló (optimista)", -z)):
        sor = {"burkolo": nev}
        for cel in CELOK:
            if zz is None:
                e = optimumok.get(cel)
            else:
                f2 = replace(fel, ovatos=True, z=zz)
                e = futtat_egy(f2, cel, "cellas") if len(m.valtozok) <= CELLAS_MAX else None
                e = e or futtat_egy(f2, cel, "pso")
            if e:
                sor[cel] = {**{v.nev: e[v.nev] for v in m.valtozok}, "T": e.get("T_ovatos", e["T"]), cel: e[cel]}
        ki["sorok"].append(sor)
    return ki


def modell_info(me) -> Optional[Dict]:
    """A modellalkotás összefoglalója a JSON-kimenethez: a választott modell és a jelöltek hibái (kihagyásos / kereszt-
    validált RMSE ln T-ben, medián és ÁTLAGOS százalékos eltérés T-ben – javaslat 2), szimbolikus módban a képlet adatai."""
    if me is None:
        return None
    t = me.osszefoglalo()
    ki = {"valasztott": me.valasztott,
          "jeloltek": [{"jelolt": r["jelölt"], "parameter": int(r["paraméter"]), "valaszthato": bool(r["választható"]),
                        "valasztott": bool(r["választott"]), "loo_rmse_lnT": r["loo_rmse"],
                        "loo_atlag_pct": r["loo_atlag_pct"], "loo_median_pct": r["loo_median_pct"],
                        "megjegyzes": r["megjegyzés"] or ""} for _, r in t.iterrows()]}
    if me.szimbolikus:
        sz = me.szimbolikus
        ki["szimbolikus"] = {k: sz.get(k) for k in ("keplet", "meret", "hajtas", "ajanlott", "osszevetes", "stabilitas",
                                                     "hiba_gorbe")}
    return ki


def _egzakt_ok(fel):
    from .optimum import log_konvex_feladat
    return log_konvex_feladat(fel)


def eredmeny(fel: OptFeladat, megoldo: str = "auto", referencia: Optional[Dict] = None, erzekenyseg: bool = True,
             modell_info: Optional[Dict] = None) -> Dict:
    """A teljes eredmény (felület, CLI, JSON)."""
    ki = {"muveletelem": fel.muveletelem.kod, "muveletelem_nev": fel.muveletelem.nev, "optimumok": {},
          "portfolio": {}, "figyelmeztetesek": [], "eltartam_modell": fel.eltartam.leiras,
          "eltartam_tipus": getattr(fel.eltartam, "tipus", ""), "ervenyesseg": fel.ervenyesseg,
          "ovatos": fel.ovatos, "z": fel.z}
    ki["figyelmeztetesek"] += valtozoszam_figyelmeztetes(len(fel.muveletelem.valtozok))      # V-2
    if fel.ovatos:
        from .optimum import valoszinuseg_zbol, van_szoras
        ki["ovatos_valoszinuseg"] = valoszinuseg_zbol(fel.z)        # P(T ≥ T_óv), normális ln T-hiba mellett
        if not van_szoras(fel.eltartam):
            ki["figyelmeztetesek"].append("Az óvatos optimumnak itt nincs hatása: a megadott éltartam-összefüggésnek nincs "
                                          "bizonytalanságbecslése (csak pontokból épített modellnél van).")
    if modell_info:
        ki["modell"] = modell_info
    for cel in CELOK:
        p = optimalizal(fel, cel, megoldo)
        ki["portfolio"][cel] = {"ajanlott": p["ajanlott"], "egyezes": p["egyezes"], "max_elteres_pct": p["max_elteres_pct"],
                                "ujrafuttatva": p["ujrafuttatva"], "indoklas": p["indoklas"],
                                "nem_alkalmazhato": p["nem_alkalmazhato"],
                                "megoldok": {m: ({k: e[k] for k in (cel, "vc", "kiertekelesek", "ido", "seed")
                                                  if k in e} if e else None) for m, e in p["eredmenyek"].items()},
                                "lokalis_minimumok": (p["eredmenyek"].get("cellas") or {}).get("lokalis_minimumok", [])}
        e = p["eredmenyek"].get(p["ajanlott"]) if p["ajanlott"] else None
        ki["optimumok"][cel] = e
        if e is None:
            ki["figyelmeztetesek"].append(f"{CEL_NEV[cel].capitalize()}: nincs megengedett megoldás (a gép, a szerszám és "
                                          "az éltartam-modell tartománya együtt nem enged meg pontot).")
        else:
            for j in e["jelzesek"]:
                s = f"{CEL_NEV[cel].capitalize()}-optimum: {j}."
                if s not in ki["figyelmeztetesek"]:
                    ki["figyelmeztetesek"].append(s)
            if p["egyezes"] == "nem egyezik":
                ki["figyelmeztetesek"].append(f"{CEL_NEV[cel].capitalize()}: a megoldók nem egyeznek – az eredmény bizonytalan.")
    if referencia:
        r = pont(fel, referencia, "K_m")
        r["valtozas_pct"] = {}
        for cel in CELOK:
            e = ki["optimumok"][cel]
            if e:
                r["valtozas_pct"][cel] = 100 * (e[cel] / r[cel] - 1)
                r["valtozas_pct"]["K" if cel == "K_m" else "t_d"] = 100 * (e["K" if cel == "K_m" else "t_d"] /
                                                                             r["K" if cel == "K_m" else "t_d"] - 1)
        ki["referencia"] = r
        if not r["megengedett"]:
            ki["figyelmeztetesek"].append("A megadott jelenlegi beállítás nem teljesíti az összes korlátot: "
                                          + ", ".join(k for k, v in r["kihasznaltsag"].items() if v > 1 + 1e-9) + ".")
    if erzekenyseg and ki["optimumok"]["K_m"]:
        x = {v.nev: ki["optimumok"]["K_m"][v.nev] for v in fel.muveletelem.valtozok}
        ki["gazdasagi_erzekenyseg"] = gazdasagi_erzekenyseg(fel, x, megoldo)
    sav = dontesi_sav(fel, ki["optimumok"]) if not fel.ovatos else None
    if sav:
        ki["dontesi_sav"] = sav
    # D9: javasolt következő próba (csak bizonytalanságot adó modellnél)
    from .kovetkezo_proba import javasol
    jav = javasol(fel, ki["optimumok"]["K_m"])
    if jav:
        ki["javasolt_probak"] = jav
    return ki


def _json(x):
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _json(x.tolist())
    return x


def json_ba(eredm: Dict, fajl: Optional[str] = None) -> str:
    s = json.dumps(_json(eredm), ensure_ascii=False, indent=1)
    if fajl:
        with open(fajl, "w", encoding="utf-8") as f:
            f.write(s)
    return s
