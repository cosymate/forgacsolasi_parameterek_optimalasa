"""Több műveletelem összegzése egy munkadarabra (D-terv D7 – a konzulensi döntéstől függő, opcionális kiegészítés).

A konzulens megjegyzése szerint egy műveletelemnél a célfüggvény a MŰVELETELEMRE ESŐ költség és idő; a darabköltség és a
darabidő a teljes munkadarabra vonatkozik:
    K_darab = Σ_i K_m,i + K_M·t_mell          t_darab = Σ_i t_m,i + t_mell
ahol K_m,i és t_m,i az i-edik műveletelem (saját szerszámmal, saját éltartam-összefüggéssel) célfüggvénye, t_mell a
munkadarab mellékideje (befogás, mérés, szerszámváltás a műveletelemek között – darabonként egyszer).
Ha a műveletelemek KÜLÖN szerszámmal dolgoznak és a döntési változóik függetlenek, a feladat szétválik: a darab-optimum
a műveletelemenkénti optimumok összege (minden műveletelem saját mellékidő nélkül optimálandó – ezt teszi ez a modul).
Közös szerszám (azonos él több műveletelemen) esetén az élhasználat csatolja őket (Σ t_g,i/T_i) – ez kitekintés.

A feladatleíró: {"verzio": 1, "munkadarab": {"t_mell": …, "K_M": …}, "muveletelemek": [feladat, feladat, …]}
(minden elem egy műveletelem-feladatleíró, a mellékidejük nem számít; a K_M a darabszintű mellékidő költségéhez kell).
"""
from __future__ import annotations

from typing import Dict, List

from .feladatleiro import betolt
from .optimum import optimalizal

CELOK = ("K_m", "t_m")


def osszegez(muveletelemek: List[Dict], t_mell: float = 0.0, K_M: float = None, megoldo: str = "auto") -> Dict:
    """Műveletelemenként optimál (mellékidő nélkül), majd összegez. Visszaad: {'muveletelemek': [...], 'K_darab',
    't_darab' (célfüggvényenként: a költségoptimumok összege, ill. az időoptimumok összege), 'figyelmeztetesek'}."""
    elemek, figy = [], []
    for i, d in enumerate(muveletelemek, 1):
        d = {**d, "gazdasagi": {**d["gazdasagi"], "t_mell": 0.0}}
        fel, me, _, mg, uz = betolt(d)
        sor = {"sorszam": i, "muveletelem": fel.muveletelem.nev, "nev": d.get("nev", ""), "eltartam": fel.eltartam.leiras}
        for cel in CELOK:
            p = optimalizal(fel, cel, megoldo if megoldo != "auto" else mg)
            o = p["eredmenyek"].get(p["ajanlott"]) if p["ajanlott"] else None
            sor[cel] = o
            if o is None:
                figy.append(f"{i}. műveletelem ({fel.muveletelem.nev}): nincs megengedett megoldás ({cel}).")
        elemek.append(sor)
    K_M = K_M if K_M is not None else (muveletelemek[0]["gazdasagi"]["K_M"] if muveletelemek else 0.0)
    ki = {"muveletelemek": elemek, "t_mell": t_mell, "figyelmeztetesek": figy}
    if all(e["K_m"] for e in elemek):
        ki["K_darab"] = sum(e["K_m"]["K_m"] for e in elemek) + K_M * t_mell
        ki["t_darab_koltsegoptimumban"] = sum(e["K_m"]["t_m"] for e in elemek) + t_mell
    if all(e["t_m"] for e in elemek):
        ki["t_darab"] = sum(e["t_m"]["t_m"] for e in elemek) + t_mell
        ki["K_darab_idooptimumban"] = sum(e["t_m"]["K_m"] for e in elemek) + K_M * t_mell
    return ki


def betolt_munkadarab(d: Dict, megoldo: str = "auto") -> Dict:
    m = d.get("munkadarab", {})
    return osszegez(d["muveletelemek"], float(m.get("t_mell", 0.0)), m.get("K_M"), megoldo)
