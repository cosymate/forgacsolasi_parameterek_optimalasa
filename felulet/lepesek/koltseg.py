"""4. lépés – Költségek (E.3, E.9): gépóradíj, élköltség, csereidő kötelező (piros csillag); a mellékidő és a jelenlegi
beállítás opcionális – kapcsoló nélkül, csillag nélküli mezőkként (2026-10-28, a felhasználó kérése)."""
import streamlit as st

from ..allapot import dontesi_valtozok
from ..komponensek.mezok import fejlec, hianylista, lab, szam


def megjelenit(fd):
    hely = fejlec("koltseg")
    c = st.columns(4)
    with c[0]:
        szam(fd, "gazdasagi.K_M", "Gépóradíj K_M", "Ft/min", True,
             "A gép és a kezelő költsége percre vetítve (pl. 8000 Ft/óra ≈ 133 Ft/min; a példákban 132,69 Ft/min).")
    with c[1]:
        szam(fd, "gazdasagi.K_S", "Élköltség K_sz", "Ft/él",
             sugo="Egy vágóél költsége: a lapka ára osztva az élek számával (a példákban 990 Ft/él).")
    with c[2]:
        szam(fd, "gazdasagi.t_cs", "Szerszámcsere-idő t_cs", "min",
             sugo="Egy élcsere ideje a gép állásával együtt (a példákban 2 min).")
    with c[3]:
        szam(fd, "gazdasagi.t_mell", "Műveletelemre eső mellékidő t_mell", "min", False,
             "A műveletelem idejének a főidőn és a szerszámcserén kívüli része (pl. megközelítés, gyorsmenet). Az optimum "
             "helyét nem változtatja, csak a kiírt értéket (Somló 1982, 47. o.); ha megadod, az eredmény a mellékidővel "
             "együtt is mutatja a műveletelem költségét és idejét.")
    if not isinstance(fd.get("referencia"), dict):
        fd["referencia"] = {}
    valt = dontesi_valtozok(fd)
    if valt:
        st.markdown("**Jelenlegi beállítás** :gray[– ha megadod, az eredmény megmutatja, mennyit nyersz hozzá képest]")
        c = st.columns(4)
        for i, v in enumerate(valt):
            with c[i % 4]:
                szam(fd, f"referencia.{v.nev}", f"Jelenlegi {v.cimke}", v.egyseg, False, k=f"ref_{v.nev}")
    lab(fd, "koltseg", hianylista(hely, fd, "koltseg"))
