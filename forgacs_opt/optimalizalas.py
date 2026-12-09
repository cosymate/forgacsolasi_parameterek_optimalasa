"""Egységes belépési pont: a módszer (rácskeresés, genetikus algoritmus, részecskeraj, egzakt log-konvex)
paraméterrel választható. Több megoldó együttes futtatása és az ajánlás: forgacs_opt.portfolio."""
from __future__ import annotations

from . import racskereses, genetikus, raj


def _egzakt(feladat, szerszam, gep, gazd, cel="K", **opciok):
    from .egzakt import log_konvex
    return log_konvex(feladat, szerszam, gep, gazd, cel=cel, **opciok)


MODSZEREK = {"racs": racskereses.optimalizal, "ga": genetikus.optimalizal_ga, "pso": raj.optimalizal_pso,
             "egzakt": _egzakt}


def optimalizal(feladat, szerszam, gep, gazd, cel="K", modszer="racs", **opciok):
    """cel: 'K' vagy 't_d'; modszer: 'racs', 'ga', 'pso' vagy 'egzakt' (csak hatványfüggvényes modellekre). Az opciók a
    választott módszernek szólnak (rácskeresés: pontok, finomitas; GA: beallitas=GABeallitas(...);
    PSO: beallitas=PSOBeallitas(...))."""
    if modszer not in MODSZEREK:
        raise ValueError(f"Ismeretlen módszer: {modszer!r} (lehetséges: {', '.join(MODSZEREK)})")
    return MODSZEREK[modszer](feladat, szerszam, gep, gazd, cel=cel, **opciok)
