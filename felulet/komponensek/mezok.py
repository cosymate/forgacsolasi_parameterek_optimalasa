"""Beviteli mezők és a lépések váza (E.2): kötelező mező piros csillaggal és üres alapértékkel, opcionális mező szürke
jelöléssel; a lépés fejlécében a hiányzó adatok piros összesítője; „Vissza” / „Tovább” gomb (tiltott, amíg hiányzik
kötelező adat vagy érvénytelen érték van)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import streamlit as st

from ..allapot import get, set_
from ..definiciok import LEPES_KODOK, LEPESEK
from .kotelezo import hianyzo, hibak


def kulcs(nev: str) -> str:
    """Widget-kulcs a feladat verziójával: betöltéskor minden mező újra a feladatból töltődik."""
    return f"{nev}__{st.session_state.get('v', 0)}"


def egysegjel(egyseg: str) -> str:
    """Egységes mértékegység-jelölés a felületen (2026-10-28): „név [egység]”; mértékegység nélküli mennyiségnél semmi."""
    return f" [{egyseg}]" if egyseg and egyseg not in ("–", "-") else ""


def cimke(c: str, egyseg: str = "", kotelezo: bool = True) -> str:
    """Mezőcímke: kötelező mezőnél piros csillag; opcionálisnál nincs jelölés (2026-10-28, a felhasználó kérése)."""
    return f":red[\\*] {c}{egysegjel(egyseg)}" if kotelezo else f"{c}{egysegjel(egyseg)}"


def szam(fd, ut: str, c: str, egyseg: str = "", kotelezo: bool = True, sugo: Optional[str] = None,
         k: Optional[str] = None, rejtett_cimke: bool = False):
    """Számmező a feladat `ut` útvonalához kötve; az üres érték None (nem 0)."""
    v = get(fd, ut)
    x = st.number_input(cimke(c, egyseg, kotelezo), value=None if v is None else float(v),
                        key=kulcs(k or ut), help=sugo or None, format="%g", step=None,
                        placeholder="kötelező" if kotelezo else "",
                        label_visibility="collapsed" if rejtett_cimke else "visible")
    set_(fd, ut, None if x is None or not np.isfinite(x) else float(x))
    return x


def ugrik(lepes: str):
    """Lépésváltás (gomb-visszahívás): a ponttábla-szerkesztő a következő megjelenéskor újra a feladatból töltődik."""
    if st.session_state.get("lepes") != lepes:
        st.session_state.pop("pt_alap", None)
        st.session_state["ptv"] = st.session_state.get("ptv", 0) + 1
    st.session_state["lepes"] = lepes
    st.session_state.setdefault("latott", set()).add(lepes)


def fejlec(lepes: str):
    """A lépés címe + egy hely a hiánylistának (a lépés végén töltődik ki, a mezők aktuális értékével)."""
    i = LEPES_KODOK.index(lepes)
    st.subheader(f"{i + 1}. {LEPESEK[i][1]}")
    return st.empty()


def hianylista(hely, fd, lepes: str):
    h, e = hianyzo(fd, lepes), hibak(fd, lepes)
    sorok = []
    if h:
        nev = ", ".join(c for c, _ in h[:6]) + (f" és még {len(h) - 6}" if len(h) > 6 else "")
        sorok.append(f":red[**{len(h)} kötelező adat hiányzik:** {nev}]")
    sorok += [f":red[⚠ {x}]" for x in e[:3]]
    if sorok:
        hely.markdown("  \n".join(sorok))
    return not h and not e


def lab(fd, lepes: str, kesz: bool):
    """Vissza / Tovább gombok a lépés alján."""
    i = LEPES_KODOK.index(lepes)
    c = st.columns([1, 1, 4])
    if i > 0:
        c[0].button("← Vissza", on_click=ugrik, args=(LEPES_KODOK[i - 1],), width="stretch", key=f"vissza_{lepes}")
    if i < len(LEPES_KODOK) - 1:
        c[1 if i > 0 else 0].button("Tovább →", on_click=ugrik, args=(LEPES_KODOK[i + 1],), type="primary",
                                    disabled=not kesz, width="stretch", key=f"tovabb_{lepes}")   # F9: az 1. lépésen balra
        if not kesz:
            c[2].caption("A „Tovább” a hiányzó / hibás adatok pótlása után aktív.")


def szamfmt(x, t: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    if round(x, t) == 0:
        x = 0.0
    return f"{x:,.{t}f}".replace(",", " ").replace(".", ",")
