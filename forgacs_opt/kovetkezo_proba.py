"""Javasolt következő próba (D-terv D9, opcionális): hol érdemes a következő üzemi próbát / mérést elvégezni?

Elv (a Bayes-optimálás felé mutató egyszerű változat): a „jó” tartományban – a megengedett pontok közül azok, amelyek
költsége legfeljebb (1 + tűrés)-szerese az optimumnak – az a beállítás a leghasznosabb, ahol a modell a legbizonytalanabb
(legnagyobb σ(ln T)): egy új pont ott csökkenti legjobban az optimum körüli bizonytalanságot. Több javaslatnál a már
kiválasztott pontok környezete (log-távolság < `min_tav`) kizárt, így a javaslatok szétszórtak.
Csak bizonytalanságot adó modellnél (log-lineáris pontokból, Gauss-folyamat) értelmezett.

Tartománybővítő javaslat (javaslat 9, 2026-11-12): ha egy döntési változó mért tartománya szűk (ln(max/min) < SZUK_LOG,
lásd modellalkotas.valasztas), a hatása a pontokból nem becsülhető megbízhatóan – Johansson et al. (2018, 200. o.) szerint
a tartományokat maximalizálni kell. Ilyenkor a javaslatok közé kerül egy olyan beállítás is, amely ezt a változót a mért
tartományon túl (e^SZUK_LOG-szorosig, a felhasználó által megadott változótartományon belül) választja, a többi változót a
költségoptimumon hagyva; az éltartam ott extrapolált becslés (jelölve). Ez a modelltípustól független.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import numpy as np

from .optimum import OptFeladat, elokeszit, ertekel


def tartomanybovito(fel: OptFeladat, optimum: Dict) -> List[Dict]:
    """A szűk mért tartományú döntési változókhoz egy-egy tartománybővítő próba (lásd a modul leírását)."""
    from .modellalkotas.valasztas import SZUK_LOG, szuk_tartomanyok
    if optimum is None or fel.pontok is None or not len(fel.pontok):
        return []
    f2 = replace(fel, ervenyesseg="jelzes", ovatos=False)          # a mért tartományon kívül is kiértékelhető
    g, szabad, rog, _ = elokeszit(f2)
    V = {k: fel.pontok[k].to_numpy(float) for k in szabad if k in fel.pontok}
    ki = []
    for k, (lo, hi) in szuk_tartomanyok(V).items():
        ulo, uhi = szabad[k]
        jeloltek = [v for v in (min(uhi, hi * np.exp(SZUK_LOG)), max(ulo, lo * np.exp(-SZUK_LOG)))
                    if v > hi * 1.01 or v < lo * 0.99]
        legjobb = None
        for v in jeloltek:
            x = {**{n: float(optimum[n]) for n in szabad}, **rog, k: float(v)}
            e = ertekel(f2, {n: np.array([x[n]]) for n in x}, g)
            if not bool(np.asarray(e["ok"]).ravel()[0]):
                continue
            km = float(np.asarray(e["K_m"]).ravel()[0])
            if legjobb is None or km < legjobb[1]:
                legjobb = (x, km, e)
        if legjobb is None:
            continue
        x, km, e = legjobb
        sz = lambda a: f"{a:.3g}".replace(".", ",")
        p = {**{n: x[n] for n in szabad}, "T": float(np.asarray(e["T"]).ravel()[0]), "K_m": km,
             "K_m_tobblet_pct": float(100 * (km / optimum["K_m"] - 1)), "tartomanybovito": k,
             "indok": f"a(z) {k} mért tartománya szűk ({sz(lo)}–{sz(hi)}) – ez a próba kiterjeszti (az éltartam itt "
                      "extrapolált becslés)"}
        if "lnT_szoras" in e:
            p["lnT_szoras"] = float(np.asarray(e["lnT_szoras"]).ravel()[0])
        ki.append(p)
    return ki


def javasol(fel: OptFeladat, optimum: Dict, db: int = 3, tures: float = 0.10, min_tav: float = 0.10,
            minta: int = 4000, seed: int = 0) -> List[Dict]:
    if optimum is None:
        return []
    try:
        bov = tartomanybovito(fel, optimum)
    except Exception:                          # a javaslat csak segítség – hiba esetén kimarad
        bov = []
    if getattr(fel.eltartam, "allando_szoras", False):
        return bov                    # helyfüggetlen szórásnál (szimbolikus regresszió) a „legbizonytalanabb hely” nem értelmes
    g, szabad, rog, _ = elokeszit(fel)
    if not szabad:
        return bov
    db = max(1, db - len(bov))
    rng = np.random.default_rng(seed)
    nevek = list(szabad)
    L = np.column_stack([rng.uniform(np.log(szabad[k][0]), np.log(szabad[k][1]), minta) for k in nevek])
    x = {k: np.exp(L[:, i]) for i, k in enumerate(nevek)}
    x.update({k: np.full(minta, v) for k, v in rog.items()})
    e = ertekel(fel, x, g)
    if "lnT_szoras" not in e:
        return bov
    jo = np.asarray(e["ok"], bool) & (np.asarray(e["K_m"]) <= optimum["K_m"] * (1 + tures))
    if not jo.any():
        return bov
    sz = np.where(jo, np.asarray(e["lnT_szoras"], float), -np.inf)
    ki = []
    for _ in range(db):
        i = int(np.argmax(sz))
        if not np.isfinite(sz[i]):
            break
        ki.append({**{k: float(x[k][i]) for k in nevek}, "T": float(e["T"][i]), "lnT_szoras": float(sz[i]),
                   "K_m": float(e["K_m"][i]), "K_m_tobblet_pct": float(100 * (e["K_m"][i] / optimum["K_m"] - 1)),
                   "indok": "a legnagyobb modellbizonytalanság a költségoptimum +"
                            f"{100 * tures:.0f}%-os környezetében".replace(".", ",")})
        tav = np.sqrt(np.sum((L - L[i]) ** 2, axis=1))
        sz[tav < min_tav] = -np.inf
    return bov + ki
