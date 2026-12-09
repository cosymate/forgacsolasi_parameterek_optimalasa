"""Műveletelem-könyvtár (D-terv D.3): közös interfész + megvalósítások.

    MUVELETELEMEK["hosszesztergalas" | "furas" | "homlokmaras" | "egyeni"]
Az „egyeni” (általános) műveletelem saját döntési változókkal: muveletelem("egyeni", geometria) – E-terv E.5.
"""
from typing import Dict, Optional

from .alap import Korlatadat, Mezo, Muveletelem, Szerszamadat, Valtozo
from .egyeni import Egyeni, sablon
from .esztergalas import KulsoHosszesztergalas, ra_becsles, woxen_he
from .furas import Furas
from .maras import Homlokmaras

MUVELETELEMEK = {m.kod: m for m in (KulsoHosszesztergalas(), Furas(), Homlokmaras(), Egyeni())}


def muveletelem(kod: str, geometria: Optional[Dict] = None) -> Muveletelem:
    if kod not in MUVELETELEMEK:
        raise ValueError(f"Ismeretlen műveletelem: {kod!r} (lehetséges: {', '.join(MUVELETELEMEK)}).")
    if kod == "egyeni" and geometria and geometria.get("valtozok"):
        return Egyeni(geometria)
    return MUVELETELEMEK[kod]
