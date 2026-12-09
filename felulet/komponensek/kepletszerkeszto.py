"""Képletszerkesztő (E-terv E.7, 1. fázis): egy szövegmező, amely program-alakot, LaTeX-et (pl. Wordből: Egyenlet →
LaTeX formátum, másolás) és a Word lineáris alak alapeseteit is elfogadja; mellette szedett előnézet, változó-hozzárendelés
(szimbólum → a program változója vagy állandó) és próbaszámítás. A feldolgozás: forgacs_opt.kepletatalakito.feldolgoz."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import streamlit as st

from forgacs_opt.kepletatalakito import ALLANDO, _nev_tex, feldolgoz, latexre
from forgacs_opt.kepletertelmezo import Keplet

from ..allapot import get, set_
from .mezok import cimke, kulcs, szamfmt

FORMATUM = {"latex": "LaTeX", "unicodemath": "Word lineáris (UnicodeMath)", "program": "program-alak"}
ALLANDO_FELIRAT = "állandó (szám)"


def kepletszerkeszto(fd, ut_eredeti: str, ut_vegleges: str, ut_nevek: str, ut_szamok: str, valtozok: Sequence[str],
                     elotag: str, c: str, peldak: str, minta: Optional[Dict[str, float]] = None,
                     minta_nev: str = "T", minta_egyseg: str = "min", allando_engedett: bool = True) -> Optional[str]:
    eredeti = st.text_area(cimke(c), value=get(fd, ut_eredeti) or "", key=kulcs(f"{elotag}_szoveg"), height=68,
                           placeholder=peldak,
                           help="Elfogadott: program-alak (vc^-4,5 · f^-2,7), LaTeX (\\frac{…}{…}, v_c^{…}), Word lineáris alak. "
                                "Szorzásjel elhagyható szóközzel. Függvények: exp, ln, log10, sqrt, min, max, abs.")
    set_(fd, ut_eredeti, eredeti or None)
    nevek = dict(get(fd, ut_nevek, {}) or {})
    szamok = dict(get(fd, ut_szamok, {}) or {})
    r = feldolgoz(eredeti, valtozok, nevek, szamok)
    if r["ures"]:
        set_(fd, ut_vegleges, None)
        return None
    if r["hiba"] and not r["program"]:
        st.error(r["hiba"])
        set_(fd, ut_vegleges, None)
        return None
    bal, jobb = st.columns([3, 2])
    with bal:
        st.caption(f"Felismert formátum: {FORMATUM[r['formatum']]} – így értettem:")
        try:
            st.latex(latexre(r["program"]))
        except Exception:                     # szerkezeti hibánál nincs szedett előnézet – a hibaüzenet lent látszik
            st.code(r["program"], language="text")
    # letisztítás (2026-11-10): ha minden szimbólum neve egy ismert névvel egyezik, a hozzárendelés magától adódik –
    # a rács ilyenkor csak lenyílóban látszik (átállítható marad); ha van hozzárendelendő szimbólum, közvetlenül
    magatol = bool(r["szimbolumok"]) and all(r["nevek"].get(s) == s for s in r["szimbolumok"])
    with jobb:
        tarto = (st.expander(f"Szimbólumok hozzárendelése :gray[({len(r['szimbolumok'])} – név szerint, magától)]")
                 if magatol else st.container())
    with tarto:
        st.caption("A képlet szimbólumai → a program változói (" + ", ".join(valtozok) + ")")
        opciok = list(valtozok) + ([ALLANDO_FELIRAT] if allando_engedett else [])
        cols = st.columns(min(3, max(1, len(r["szimbolumok"]))))
        for i, s in enumerate(r["szimbolumok"]):
            with cols[i % len(cols)]:
                aktualis = r["nevek"].get(s)
                idx = opciok.index(aktualis) if aktualis in opciok else (len(opciok) - 1 if allando_engedett else None)
                val = st.selectbox(f"${_nev_tex(s)}$", opciok, index=idx, key=kulcs(f"{elotag}_nev_{s}"),
                                   placeholder="válassz…")
                nevek[s] = ALLANDO if val == ALLANDO_FELIRAT else val
                if val == ALLANDO_FELIRAT:
                    x = st.number_input(cimke(f"${_nev_tex(s)}$ értéke"),
                                        value=None if szamok.get(s) is None else float(szamok[s]), format="%g", step=None,
                                        key=kulcs(f"{elotag}_szam_{s}"), placeholder="kötelező",
                                        label_visibility="collapsed")
                    szamok[s] = x
    set_(fd, ut_nevek, nevek)
    set_(fd, ut_szamok, {k: v for k, v in szamok.items() if v is not None})
    r = feldolgoz(eredeti, valtozok, nevek, szamok)
    if r["hiba"]:
        st.error(r["hiba"])
    elif r["hianyzo"]:
        st.markdown(":red[Hozzárendelés hiányzik: " + ", ".join(f"${_nev_tex(s)}$" for s in r["hianyzo"]) + "]")
    set_(fd, ut_vegleges, r["vegleges"])
    if r["vegleges"] and minta:
        try:
            k = Keplet(r["vegleges"], valtozok)
            ertek = float(k(**{kk: minta[kk] for kk in k.hasznalt if kk in minta}))
            pont = ", ".join(f"{kk} = {minta[kk]:.4g}".replace(".", ",") for kk in sorted(k.hasznalt) if kk in minta)
            st.caption(f"Próbaszámítás: {minta_nev} = {szamfmt(ertek, 3)} {minta_egyseg} ({pont}).")
        except Exception as hiba:               # a próba csak tájékoztat
            st.caption(f"Próbaszámítás nem sikerült: {hiba}")
    return r["vegleges"]
