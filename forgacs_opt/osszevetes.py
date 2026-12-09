"""Optimáló módszerek összevetése azonos feladaton (B4): GA (saját), PSO (saját), differenciális evolúció (scipy),
rácskeresés és – hatványfüggvényes modellnél – a log-konvex egzakt megoldás.

A GA, a PSO és a DE PONTOSAN ugyanazt a normált feladatot kapja (`Problema`): n változó a [0, 1] intervallumon
(a keresési határok közé log-skálán leképezve), a kiértékelő (cél, korlátsértés) párt ad. A GA és a PSO Deb
szabályaival kezeli a korlátokat; a DE-nek a scipy saját (skalár) felülete kell, ezért ott a Deb-szabályokkal
egyenértékű „megengedett előbb” skalárrá alakítás: cél, ha megengedett, különben NAGY + sértés (bármely megengedett
pont jobb bármely nem megengedettnél; két nem megengedett közül a kisebb sértésű a jobb).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .folyamat import ertekel, keresesi_hatarok
from .genetikus import GABeallitas, ga_minimalizal
from .raj import PSOBeallitas, raj_minimalizal

NAGY = 1e9


@dataclass
class Problema:
    kiertekel: Callable          # X (db, n) ∈ [0, 1] → (cél, sértés)
    n: int
    lo: np.ndarray               # ln-határok
    hi: np.ndarray
    leiras: str = ""

    def dekodol(self, X):
        return np.exp(self.lo + np.asarray(X) * (self.hi - self.lo))


def egyfogas_problema(feladat, szerszam, gep, gazd, cel="K") -> Optional[Problema]:
    vc_lo, vc_hi, f_lo, f_hi = keresesi_hatarok(feladat, szerszam, gep)
    if vc_lo > vc_hi or f_lo > f_hi:
        return None
    p = Problema(None, 2, np.log([vc_lo, f_lo]), np.log([vc_hi, f_hi]), "egy fogás (vc, f)")

    def kiertekel(X):
        P = p.dekodol(X)
        e = ertekel(P[:, 0], P[:, 1], feladat, szerszam, gep, gazd)
        return e[cel], e["sertes"]

    p.kiertekel = kiertekel
    return p


def tobbfogas_problema(feladat, szerszam, gep, gazd, cel="K", terv=None) -> Optional[Problema]:
    """A többfogásos GA négyváltozós feladata (vc,r, f,r, vc,f, f,f) rögzített fogástervvel (alapból az első jelölt)."""
    from .tobbfogas import _szakasz_ertekel, _szakasz_hatarok, _szakaszok, fogastervek
    terv = terv or fogastervek(feladat, szerszam, szerszam)[0]
    szakaszok = _szakaszok(feladat, terv, szerszam, szerszam)
    h = [_szakasz_hatarok(s, feladat, gep) for s in szakaszok]
    if any(x[0] > x[1] or x[2] > x[3] for x in h):
        return None
    p = Problema(None, 2 * len(szakaszok), np.log([[x[0], x[2]] for x in h]).ravel(),
                 np.log([[x[1], x[3]] for x in h]).ravel(), f"többfogás ({terv.leiras})")
    mellek = gazd.K_M * gazd.t_mell if cel == "K" else gazd.t_mell

    def kiertekel(X):
        P = p.dekodol(X)
        ossz, sertes = mellek, 0.0
        for j, s in enumerate(szakaszok):
            e = _szakasz_ertekel(P[:, 2 * j], P[:, 2 * j + 1], s, feladat, gep, gazd)
            ossz, sertes = ossz + e[cel], sertes + e["sertes"]
        return ossz, sertes

    p.kiertekel = kiertekel
    return p


def _eredmeny(p, x, cel, sertes, kiertekelesek, t0):
    return {"x": p.dekodol(x), "cel": float(cel) if sertes <= 0 else np.nan, "megengedett": bool(sertes <= 0),
            "kiertekelesek": int(kiertekelesek), "ido": time.perf_counter() - t0}


def fut_ga(p: Problema, seed: int):
    t0 = time.perf_counter()
    r = ga_minimalizal(p.kiertekel, p.n, GABeallitas(seed=seed))
    return _eredmeny(p, r["x"], r["cel"], r["sertes"], r["kiertekelesek"], t0)


def fut_pso(p: Problema, seed: int):
    t0 = time.perf_counter()
    r = raj_minimalizal(p.kiertekel, p.n, PSOBeallitas(seed=seed))
    return _eredmeny(p, r["x"], r["cel"], r["sertes"], r["kiertekelesek"], t0)


def fut_de(p: Problema, seed: int, **opciok):
    """scipy.optimize.differential_evolution alapbeállításokkal (popsize 15, tol 0,01, polish = L-BFGS-B),
    vektorizált kiértékeléssel; a korlátok „megengedett előbb” skalárrá alakítva (lásd a modul leírását)."""
    from scipy.optimize import differential_evolution
    t0 = time.perf_counter()
    szamlalo = [0]

    def f(x):
        X = np.atleast_2d(np.asarray(x).T) if np.ndim(x) == 2 else np.asarray(x)[None, :]
        c, s = (np.asarray(v, dtype=float) for v in p.kiertekel(X))
        szamlalo[0] += len(X)
        ertek = np.where(s <= 0, np.nan_to_num(c, nan=NAGY, posinf=NAGY), NAGY + s)
        return ertek if np.ndim(x) == 2 else float(ertek[0])

    r = differential_evolution(f, [(0.0, 1.0)] * p.n, seed=seed, vectorized=True, updating="deferred", **opciok)
    c, s = (float(np.asarray(v).ravel()[0]) for v in p.kiertekel(np.asarray(r.x)[None, :]))
    return _eredmeny(p, r.x, c, s, szamlalo[0], t0)


MODSZEREK = {"GA": fut_ga, "DE": fut_de, "PSO": fut_pso}
