"""Célzott hibaüzenetek (a felhasználó kérése, H2): nyers hibaüzenet / traceback helyett MONDAT arról, mi a gond, mit
tehet a felhasználó, és – ha a hiba egy másik lépés adatából ered – gomb az adott lépéshez.

A számítási mag (forgacs_opt) a felhasználói adatból eredő hibákat érthető magyar ValueError-üzenettel jelzi (pl. „Kevés pont
a modellalkotáshoz…”, KepletHiba); ezeket kulcsszavak alapján a megfelelő lépéshez rendeljük. Minden más kivétel PROGRAMHIBA:
rövid üzenet, a technikai részletek egy lenyílóban (hogy a felhasználó jelezni tudja)."""
from __future__ import annotations

import traceback
from typing import Dict, Optional

import streamlit as st
from streamlit.runtime.scriptrunner_utils.exceptions import ScriptControlException

from ..definiciok import LEPES_KODOK, LEPESEK
from .mezok import ugrik

# kulcsszó (kisbetűvel) → a lépés, ahol a felhasználó javíthat
LEPES_MINTAK = (
    (("pont", "éltartam", "modellalkot", "vágósebesség nem változik", "colding", "képlet", "szimbólum", "nevező",
      "taylor-kitevő", "kiterjesztés"), "eltartam"),
    (("hiányzó adat", "fogásszélesség", "tartománya érvénytelen", "segédmennyiség", "főidő", "változó", "foglalt név",
      "korlát határa"), "munkadarab"),
    (("k_m", "k_s", "t_cs", "költség"), "koltseg"),
)


def vezerlo_kivetel(hiba: BaseException) -> bool:
    """A Streamlit saját vezérlő kivételei (st.rerun, st.stop) – ezeket tovább kell engedni."""
    return isinstance(hiba, ScriptControlException)


def ertelmez(hiba: BaseException) -> Dict:
    """{ismert, uzenet, lepes, reszletek}: ismert = a felhasználó adatából eredő, megnevezhető ok."""
    ismert = isinstance(hiba, ValueError) and str(hiba).strip() != ""
    uzenet = str(hiba).strip()
    lepes = None
    if ismert:
        kis = uzenet.lower()
        lepes = next((l for minta, l in LEPES_MINTAK if any(m in kis for m in minta)), None)
    else:
        uzenet = ("Váratlan programhiba történt – ez nem a megadott adatok hibája. Próbáld újra, vagy töltsd be újra a "
                  "feladatot; ha ismétlődik, a lenti technikai részletekkel jelezd.")
    return {"ismert": ismert, "uzenet": uzenet, "lepes": lepes,
            "reszletek": "".join(traceback.format_exception(type(hiba), hiba, hiba.__traceback__))[-3000:]}


def hiba_doboz(info: Dict, aktualis: Optional[str] = None, cim: str = ""):
    """Az értelmezett hiba megjelenítése: üzenet, ugrógomb a javítás helyére, programhibánál a részletek lenyílóban."""
    st.error((f"**{cim}** " if cim else "") + info["uzenet"], icon=":material/error:")
    if info.get("lepes") and info["lepes"] != aktualis:
        i = LEPES_KODOK.index(info["lepes"])
        st.button(f"Ugrás a javításhoz: {i + 1}. {LEPESEK[i][1]}", on_click=ugrik, args=(info["lepes"],),
                  key=f"ugras_hiba_{aktualis}_{info['lepes']}_{abs(hash(info['uzenet'])) % 10**6}")
    if not info.get("ismert"):
        with st.expander("Technikai részletek (a hiba jelzéséhez)"):
            st.code(info["reszletek"], language="text")
