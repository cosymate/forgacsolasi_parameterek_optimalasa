"""Részecskeraj-optimálás (PSO, saját implementáció) – a GA összevetéséhez (B4).

Ugyanazon a normált problémán fut, mint a GA (`ga_minimalizal`): n változó a [0, 1] intervallumon, a kiértékelő
(cel, sertes) párt ad vissza. Korlátkezelés: Deb szabályai (a személyes és a raj-legjobb frissítésénél is), így
nincs büntetősúly. Paraméterek: Clerc–Kennedy (2002) összehúzási (constriction) tényezős alak – Clerc, M., Kennedy, J.
(2002): The particle swarm – explosion, stability, and convergence in a multidimensional complex space. IEEE Trans. Evol.
Comput. 6(1), 58–73; 70. o. („Type 1''”, (4.15) egyenlet: χ = 2κ / (φ − 2 + √(φ² − 4φ)), φ > 4), 71. o. (φ = 4,1).
κ = 1, φ = 4,1 behelyettesítve χ = 0,729844; a χ a sebességfrissítés teljes jobb oldalát szorozza, v ← χ·(v + φ1(p − x) +
φ2(g − x)), φ1, φ2 ≤ φ/2 = 2,05 → kibontva w = χ = 0,7298 és c1 = c2 = χ·2,05 = 1,49618.
Sebességkorlát: a szűkített alaknál „the algorithm now requires no explicit limit V_max” (Clerc–Kennedy 2002, 70. o.);
Eberhart és Shi tág korlátja, a változó dinamikus tartománya (idézi Clerc–Kennedy 2002, 70–71. o.) → v_max = 1,0 a normált
[0, 1] térben [korábban 0,2 – ELAVULT, 2026-11-17, CLAUDE.md X4]. A határon ütköző részecske sebessége nullázódik.
Raj: 20 részecske, legfeljebb 2000 iteráció – a Clerc–Kennedy (2002) kísérleteiben használt beállítás (70. o.; 72. o.)
[korábban 40 részecske, 100·n iteráció – ELAVULT, X12]. Korai leállás: 20·n iteráció javulás nélkül (SAJÁT – S15).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .genetikus import deb_sorrend


@dataclass
class PSOBeallitas:
    raj: int = 20                       # Clerc–Kennedy (2002), 70. o.
    iteraciok: Optional[int] = 2000     # Clerc–Kennedy (2002), 70. o.; None → 100·n [korábbi alap]
    w: float = 0.7298
    c1: float = 1.49618
    c2: float = 1.49618
    v_max: float = 1.0                  # a változó tartománya (Eberhart–Shi, idézi Clerc–Kennedy 2002, 70–71. o.)
    turelem: Optional[int] = None       # None → 20·n
    tures: float = 1e-9
    seed: Optional[int] = None


def _jobb(c1, s1, c2, s2):
    """Elemenként: (c1, s1) jobb-e (c2, s2)-nél Deb szabályai szerint."""
    m1, m2 = s1 <= 0.0, s2 <= 0.0
    return (m1 & ~m2) | (m1 & m2 & (np.nan_to_num(c1, nan=np.inf) < np.nan_to_num(c2, nan=np.inf))) | (~m1 & ~m2 & (s1 < s2))


def raj_minimalizal(kiertekel: Callable, n: int, beallitas: Optional[PSOBeallitas] = None) -> dict:
    """kiertekel(X) → (cel, sertes), X alakja (db, n), elemei [0, 1]-ben. Visszaad: x, cel, sertes, kiertekelesek,
    iteraciok, tortenet (iterációnként a raj legjobb megengedett értéke)."""
    b = beallitas or PSOBeallitas()
    rng = np.random.default_rng(b.seed)
    N = b.raj
    max_it = b.iteraciok if b.iteraciok is not None else 100 * n
    turelem = b.turelem if b.turelem is not None else 20 * n

    X = rng.random((N, n))
    V = rng.uniform(-b.v_max, b.v_max, (N, n))
    c, s = (np.asarray(v, dtype=float) for v in kiertekel(X))
    P, pc, ps = X.copy(), c.copy(), s.copy()
    kiertekelesek = N
    tortenet = {"legjobb": []}
    legjobb_eddig, javulas_nelkul, it = np.inf, 0, 0

    for it in range(max_it + 1):
        g = deb_sorrend(pc, ps)[0]
        tortenet["legjobb"].append(float(pc[g]) if ps[g] <= 0 else np.nan)
        if ps[g] <= 0:
            if pc[g] < legjobb_eddig - b.tures * abs(legjobb_eddig if np.isfinite(legjobb_eddig) else pc[g]):
                legjobb_eddig, javulas_nelkul = pc[g], 0
            else:
                javulas_nelkul += 1
            if javulas_nelkul >= turelem:
                break
        if it == max_it:
            break
        r1, r2 = rng.random((N, n)), rng.random((N, n))
        V = np.clip(b.w * V + b.c1 * r1 * (P - X) + b.c2 * r2 * (P[g] - X), -b.v_max, b.v_max)
        X = X + V
        kint = (X < 0.0) | (X > 1.0)
        X = np.clip(X, 0.0, 1.0)
        V = np.where(kint, 0.0, V)
        c, s = (np.asarray(v, dtype=float) for v in kiertekel(X))
        kiertekelesek += N
        jobb = _jobb(c, s, pc, ps)
        P[jobb], pc[jobb], ps[jobb] = X[jobb], c[jobb], s[jobb]

    g = deb_sorrend(pc, ps)[0]
    return {"x": P[g].copy(), "cel": float(pc[g]), "sertes": float(ps[g]), "kiertekelesek": kiertekelesek,
            "iteraciok": it, "generaciok": it, "tortenet": tortenet}


def optimalizal_pso(feladat, szerszam, gep, gazd, cel="K", beallitas: Optional[PSOBeallitas] = None):
    """Egy fogás (vc, f) PSO-val – a kimenet azonos a GA-éval (optimalizal_ga), modszer='pso'."""
    from .folyamat import ertekel, keresesi_hatarok, pont_eredmeny
    vc_lo, vc_hi, f_lo, f_hi = keresesi_hatarok(feladat, szerszam, gep)
    if vc_lo > vc_hi or f_lo > f_hi:
        return None
    lo, hi = np.log([vc_lo, f_lo]), np.log([vc_hi, f_hi])
    dekodol = lambda X: np.exp(lo + X * (hi - lo))

    def kiertekel(X):
        P = dekodol(X)
        e = ertekel(P[:, 0], P[:, 1], feladat, szerszam, gep, gazd)
        return e[cel], e["sertes"]

    r = raj_minimalizal(kiertekel, 2, beallitas)
    if r["sertes"] > 0.0:
        return None
    vc, f = dekodol(r["x"])
    eredmeny = pont_eredmeny(float(vc), float(f), feladat, szerszam, gep, gazd, cel)
    eredmeny.update(modszer="pso", kiertekelesek=r["kiertekelesek"], generaciok=r["iteraciok"],
                    konvergencia=r["tortenet"])
    return eredmeny
