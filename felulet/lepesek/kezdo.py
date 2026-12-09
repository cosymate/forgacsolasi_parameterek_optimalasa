"""Kezdőlap (E.3, E.9): három mondat és két gomb."""
import streamlit as st

from forgacs_opt.peldak import PELDAK

from ..definiciok import PELDA_LEIRAS
from ..vezerles import pelda_betoltese, uj_feladat


def megjelenit():
    st.title("Forgácsolási paraméterek optimálása")
    st.markdown("Megadod, mit gyártasz, mit tudsz a szerszám éltartamáról és mennyibe kerül a gépóra – a program ebből "
                "kiszámolja a **legolcsóbb** és a **leggyorsabb** beállítást, és megmutatja, mennyit nyersz a jelenlegihez "
                "képest.  \nAz éltartamot pontokként (katalógus, üzemi tapasztalat, mérés) vagy képletként adhatod meg; a "
                "pontokból a program maga épít modellt.  \nBármely műveletelemhez használható, amelynek főideje felírható.")
    c = st.columns([1, 1, 3])
    c[0].button("Új feladat", type="primary", on_click=uj_feladat, width="stretch")
    if c[1].button("Példa betöltése", width="stretch"):
        st.session_state["kezdo_pelda"] = True
    if st.session_state.get("kezdo_pelda"):
        nev = st.selectbox("Példa", list(PELDAK), format_func=lambda n: PELDA_LEIRAS.get(n, n), key="kezdo_pelda_valaszto")
        st.button("Betöltés", on_click=pelda_betoltese, args=(nev,), key="kezdo_betoltes")
