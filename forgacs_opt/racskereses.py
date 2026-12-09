"""Rácskereséses optimalizáló (vc, f) szerint, rögzített fogásmélység mellett.

Nem a végleges módszer: ez a genetikus algoritmus összehasonlítási alapja.
Két lépcsőben dolgozik: durva logaritmikus rács, majd finomítás a legjobb pont körül.
"""
from __future__ import annotations

import numpy as np

from .folyamat import ertekel, keresesi_hatarok, pont_eredmeny

_hatarok = keresesi_hatarok   # régi név, visszafelé kompatibilitás


def racs_minimalizal(kiertekel, hatarok, pontok=400, finomitas=3):
    """Általános kétváltozós rácskeresés logaritmikus rácson.
    kiertekel(V, F) → (cel, sertes); hatarok = (vc_lo, vc_hi, f_lo, f_hi).
    Visszaad: ((vc, f) vagy None, kiértékelések száma).
    Egy változó rögzített, ha az alsó és a felső határa egyenlő (pl. egyszerű Taylor-modellnél f = f_ref):
    abban az irányban egyetlen rácspont van."""
    vc_lo, vc_hi, f_lo, f_hi = hatarok
    if vc_lo > vc_hi or f_lo > f_hi or (vc_lo == vc_hi and f_lo == f_hi):
        return None, 0
    lo = np.log([vc_lo, f_lo])
    hi = np.log([vc_hi, f_hi])
    pv = 1 if vc_lo == vc_hi else pontok
    pf = 1 if f_lo == f_hi else pontok
    legjobb = None
    kiertekelesek = 0
    for _ in range(finomitas + 1):
        lv = np.linspace(lo[0], hi[0], pv)
        lf = np.linspace(lo[1], hi[1], pf)
        V, F = np.meshgrid(np.exp(lv), np.exp(lf))
        cel, sertes = kiertekel(V, F)
        kiertekelesek += V.size
        cel_ertek = np.where((sertes <= 0.0) & np.isfinite(cel), cel, np.inf)
        i = np.unravel_index(np.argmin(cel_ertek), cel_ertek.shape)
        if not np.isfinite(cel_ertek[i]):
            break
        legjobb = (float(V[i]), float(F[i]))
        # finomítás: ±2 rácsosztás a legjobb pont körül, az eredeti határokon belül
        dv = 2 * (lv[1] - lv[0]) if pv > 1 else 0.0
        df = 2 * (lf[1] - lf[0]) if pf > 1 else 0.0
        lo = np.maximum(np.log(legjobb) - [dv, df], np.log([vc_lo, f_lo]))
        hi = np.minimum(np.log(legjobb) + [dv, df], np.log([vc_hi, f_hi]))
    return legjobb, kiertekelesek


def optimalizal(feladat, szerszam, gep, gazd, cel="K", pontok=400, finomitas=3):
    """cel: 'K' (legkisebb költség) vagy 't_d' (legkisebb darabidő).
    Visszaad egy szótárat az optimális ponttal, vagy None-t, ha nincs megengedett megoldás."""
    def kiertekel(V, F):
        e = ertekel(V, F, feladat, szerszam, gep, gazd)
        return e[cel], e["sertes"]

    legjobb, kiertekelesek = racs_minimalizal(kiertekel, keresesi_hatarok(feladat, szerszam, gep),
                                              pontok, finomitas)
    if legjobb is None:
        return None
    eredmeny = pont_eredmeny(*legjobb, feladat, szerszam, gep, gazd, cel)
    eredmeny.update(modszer="racs", kiertekelesek=kiertekelesek)
    return eredmeny
