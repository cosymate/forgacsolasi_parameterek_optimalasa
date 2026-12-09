"""Éltartam-modellek illesztése mérési pontokra.

    taylor_illesztes()   – kiterjesztett Taylor, log-lineáris legkisebb négyzetek (ln T-re, mint az Excel LINEST)
    colding_illesztes()  – Colding-egyenlet (5 állandó), ln T-re (alapértelmezés) vagy ln vc-re

A Colding-egyenlet ln vc-ben LINEÁRIS az átalakított paraméterekben:
    ln vc = a0 + a1·X + a2·X² + a3·Z + a4·X·Z,   X = ln he, Z = ln T
    a2 = −1/(4M),  a1 = 2H/(4M),  a0 = K − H²/(4M),  a3 = −N0,  a4 = L
ezért az ln vc-irányú illesztés egzakt (közönséges legkisebb négyzetek). Az ln T-irányú illesztés nemlineáris
(scipy.optimize.least_squares), kezdőértéke az ln vc-irányú megoldás. Éltartam-ELŐREJELZÉSRE az ln T-irány a
helyes (a hiba ott mérődik); a Johansson-értekezés 4.4. táblázata ln T-re, a 4.6. táblázata ln vc-re illesztett.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .folyamatmodul import ALAPERTELMEZETT


def taylor_illesztes(vc, f, ap, T) -> Optional[tuple]:
    """Kiterjesztett Taylor-egyenlet illesztése log-lineáris regresszióval (mint az Excel Illesztes lapja):
    ln T = a0 + a1 ln vc + a2 ln f + a3 ln ap → m = −1/a1, yv = a2/a1, xv = a3/a1, Cv = exp(−a0/a1).
    None, ha a rendszer szinguláris vagy fizikailag értelmetlen (a1 ≥ 0)."""
    X = np.column_stack([np.ones(len(vc)), np.log(vc), np.log(f), np.log(ap)])
    if np.linalg.matrix_rank(X) < 4:
        return None
    a, *_ = np.linalg.lstsq(X, np.log(T), rcond=None)
    if a[1] >= 0:
        return None
    return float(np.exp(-a[0] / a[1])), float(-1 / a[1]), float(a[2] / a[1]), float(a[3] / a[1])


def _colding_lnT(p, X, Y):
    K, H, M, N0, L = p
    return (K - (X - H) ** 2 / (4 * M) - Y) / (N0 - L * X)


def colding_illesztes(vc, f, ap, T, r_eps: float, kappa_r_deg: float, irany: str = "lnT") -> Optional[dict]:
    """A Colding-állandók (K, H, M, N0, L) illesztése. irany: 'lnT' (éltartam-előrejelzéshez) vagy 'lnvc'.
    Visszaad: {'K', 'H', 'M', 'N0', 'L', 'rms', 'irany', 'n', 'nevezo_pozitiv'}; None, ha nem illeszthető (kevés
    pont vagy M ≤ 0). 'nevezo_pozitiv' = False: van mérési pont, ahol N0 − L·X ≤ 0 → ott a T nem jósolható."""
    vc, f, ap, T = (np.asarray(v, dtype=float) for v in (vc, f, ap, T))
    he = ALAPERTELMEZETT.ekvivalens_forgacsvastagsag(f, ap, r_eps, kappa_r_deg)
    return colding_illesztes_he(vc, he, T, irany)


def colding_illesztes_he(vc, he, T, irany: str = "lnT", gyors: bool = False) -> Optional[dict]:
    """Mint a `colding_illesztes`, de az egyenértékű forgácsvastagság (he) közvetlenül adott – az általános úton a
    felhasználó he-képletéből (R-terv: a Colding csak akkor jelölt, ha a he képlete meg van adva).
    gyors = True: lazább tűrés és kevesebb függvényhívás (a kereszt-validált összevetéshez; egyes részhalmazokon a pontos
    illesztés a 10⁵-ös híváskorlátig fut)."""
    tol, nf1, nf2 = (1e-10, 3000, 3000) if gyors else (1e-15, 50000, 100000)
    vc, he, T = (np.asarray(v, dtype=float) for v in (vc, he, T))
    X = np.log(he)
    Y, Z = np.log(vc), np.log(T)
    A = np.column_stack([np.ones_like(X), X, X ** 2, Z, X * Z])
    if len(vc) < 6 or np.linalg.matrix_rank(A) < 5:
        return None
    a, *_ = np.linalg.lstsq(A, Y, rcond=None)
    if a[2] >= 0:                                          # M > 0 kell
        return None
    M = -1.0 / (4.0 * a[2])
    H = -a[1] / (2.0 * a[2])
    p = np.array([a[0] - H ** 2 * a[2], H, M, -a[3], a[4]])
    if irany == "lnvc":
        Y_mod = p[0] - (X - p[1]) ** 2 / (4 * p[2]) - (p[3] - p[4] * X) * Z
        rms = float(np.sqrt(np.mean((Y_mod - Y) ** 2)))
    elif irany == "lnT":
        # Az ln T-célfüggvénynek pólusa van (N0 − L·X = 0), és egy szabad illesztés ezen át hamis minimumba futhat
        # (ellenőrizve: az ln vc-s kezdőpontból RMS 0,221, negatív nevezővel). Ezért a nevezőt a mért X-tartomány két
        # végén paraméterezzük: d1 = N0 − L·X_min > 0, d2 = N0 − L·X_max > 0 (a nevező X-ben lineáris → minden mérési
        # pontban pozitív), korlátos illesztés több kezdőpontból, majd korlátozás nélküli finomítás.
        from scipy.optimize import least_squares
        x1, x2 = float(X.min()), float(X.max())

        def ki(q):
            L = (q[3] - q[4]) / (x2 - x1)
            return np.array([q[0], q[1], q[2], q[3] + L * x1, L])

        d = lambda N0, L, x: max(N0 - L * x, 0.05)
        kezdok = [[p[0], p[1], p[2], d(p[3], p[4], x1), d(p[3], p[4], x2)],
                  [p[0], p[1], p[2], 0.3, 0.3]]
        legjobb = None
        for q0 in kezdok:
            r = least_squares(lambda q: _colding_lnT(ki(q), X, Y) - Z, q0, method="trf", max_nfev=nf1,
                              bounds=([-np.inf, -np.inf, 1e-6, 1e-6, 1e-6], np.inf), xtol=tol, ftol=tol, gtol=tol)
            if legjobb is None or r.cost < legjobb.cost:
                legjobb = r
        r = least_squares(lambda q: _colding_lnT(q, X, Y) - Z, ki(legjobb.x), method="lm", xtol=tol, ftol=tol,
                          gtol=tol, max_nfev=nf2)
        p = r.x if np.all(r.x[3] - r.x[4] * X > 0) and r.cost <= legjobb.cost else ki(legjobb.x)
        rms = float(np.sqrt(np.mean((_colding_lnT(p, X, Y) - Z) ** 2)))
    else:
        raise ValueError(f"Ismeretlen illesztési irány: {irany!r} (lnT vagy lnvc)")
    if p[2] <= 0:
        return None
    # ln vc-irányban a nevező (N0 − L·X) egyes mérési pontokban negatív lehet (a forrás 4.6. táblázatánál is így van):
    # a vc(T) alak ott is értelmes, de az éltartam-előrejelzés nem → jelezzük
    return {"K": float(p[0]), "H": float(p[1]), "M": float(p[2]), "N0": float(p[3]), "L": float(p[4]),
            "rms": rms, "irany": irany, "n": int(len(vc)),
            "nevezo_pozitiv": bool(np.all(p[3] - p[4] * X > 0))}
