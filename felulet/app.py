"""Forgácsolási paraméterek optimálása – grafikus felület (E-terv).

    python -m streamlit run felulet/app.py

Lépésenkénti varázsló: kezdőlap → 1. művelet → 2. munkadarab és gép → 3. szerszám és éltartam → 4. költségek →
5. eredmény; súgó nézet. A feladat állapota a feladatleíró séma (bármely lépésből menthető és visszatölthető); a számítás
ugyanazon az úton fut, mint a parancssorban (forgacs_opt.feladatleiro.betolt → forgacs_opt.kimenet.eredmeny).
A korábbi felületek: regi/felulet_d6.py (D-terv első változata), regi/felulet_b.py (B-terv).
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

st.set_page_config(page_title="Forgácsolási optimum", page_icon=":material/precision_manufacturing:", layout="wide",
                   initial_sidebar_state="expanded")
warnings.simplefilter("ignore")
# E.9: egy lépés férjen el egy 1366×768-as képernyőn → kisebb felső térköz; az oldalsáv lépésgombjai balra igazítva
st.html("""<style>
[data-testid="stMainBlockContainer"] {padding-top: 1.8rem; padding-bottom: 1rem;}
[data-testid="stSidebarUserContent"] {padding-top: 0.5rem;}
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"], [data-testid="stSidebar"] .st-key-nav_muvelet button,
[data-testid="stSidebar"] [class*="st-key-nav_"] button {justify-content: flex-start;}
[data-testid="stSidebar"] [class*="st-key-nav_"] button > div {justify-content: flex-start; width: 100%; text-align: left;}
/* letisztítás (2026-11-10): a számmezők „− +” léptetőgombjai (értelmetlen 0,01-es lépés) és a szövegmezők angol
   „Press Enter to apply” felirata nem látszik; az oldalsáv 768 px magas képernyőn is görgetés nélkül elfér */
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {display: none;}
[data-testid="InputInstructions"] {display: none;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: 0.55rem;}
[data-testid="stSidebar"] hr {margin: 0.4rem 0;}
[data-testid="stSidebarHeader"] {height: 2.2rem; padding-top: 0.4rem; padding-bottom: 0;}
</style>""")

from forgacs_opt.eltartam.gyartoi import Gyartoi
from forgacs_opt.peldak import PELDAK

from felulet import sugo, vezerles
from felulet.allapot import feladat_json
from felulet.definiciok import LEPESEK, PELDA_LEIRAS
from felulet.komponensek.hibakezeles import ertelmez, hiba_doboz, vezerlo_kivetel
from felulet.komponensek.kotelezo import lepes_kesz
from felulet.komponensek.mezok import ugrik
from felulet.lepesek import eltartam, eredmeny, kezdo, koltseg, munkadarab, muvelet


@st.cache_resource
def gyartoi():
    try:
        return Gyartoi()
    except FileNotFoundError:
        return None


def sugo_megnyitasa():
    if st.session_state.get("lepes") != "sugo":
        st.session_state["elozo_lepes"] = st.session_state.get("lepes", "kezdo")
    st.session_state["lepes"] = "sugo"


def oldalsav(fd, gy):
    ss = st.session_state
    with st.sidebar:
        st.markdown("### Forgácsolási optimum")
        latott = ss.get("latott", set())
        for i, (kod, nev) in enumerate(LEPESEK, 1):
            if kod == "eredmeny":
                kesz = "eredm" in ss
            else:
                kesz = lepes_kesz(fd, kod)
            jel = "✓" if kesz and kod in latott else ("!" if kod in latott else "○")
            st.button(f"{jel}  {i}. {nev}", key=f"nav_{kod}", on_click=ugrik, args=(kod,), width="stretch",
                      type="primary" if ss.get("lepes") == kod else "tertiary")
        st.caption("✓ kész · ! hiányos · ○ hátra")
        st.divider()
        nev = st.selectbox("Példa betöltése", list(PELDAK), index=None, placeholder="válassz példát…",
                           format_func=lambda n: PELDA_LEIRAS.get(n, n), key="pelda_valaszto")
        c = st.columns(2)
        c[0].button("Betöltés", on_click=vezerles.pelda_betoltese, args=(nev,), disabled=nev is None,
                    width="stretch", key="pelda_betoltes")
        c[1].button("Új feladat", on_click=vezerles.uj_feladat, width="stretch", key="uj_feladat")
        with st.expander("Feladat mentése / betöltése"):
            st.download_button("Feladat mentése (JSON)", feladat_json(fd).encode("utf-8"), "feladat.json",
                               "application/json", width="stretch", disabled=fd.get("muveletelem") is None)
            f = st.file_uploader("Feladat betöltése (JSON)", type=["json"], key="feladat_feltoltes")
            if f is not None and ss.get("feltoltott") != (f.name, f.size):
                ss["feltoltott"] = (f.name, f.size)
                vezerles.json_betoltese(json.loads(f.getvalue().decode("utf-8")))
                st.rerun()
        st.button("Súgó: hogyan működik a program", on_click=sugo_megnyitasa, width="stretch", key="sugo_gomb",
                  icon=":material/help:")
        if gy is not None and gy.friss() is False:
            st.warning("A gyártói adatok importja elavult – futtasd: python -m forgacs_opt.gyartoi_import")


vezerles.inicializal()
fd = st.session_state["feladat"]
gy = gyartoi()
lepes = st.session_state["lepes"]
if lepes != "kezdo" and lepes != "sugo" and fd.get("muveletelem") is None and lepes != "muvelet":
    lepes = st.session_state["lepes"] = "muvelet"
try:
    if lepes == "kezdo":
        kezdo.megjelenit()
    elif lepes == "sugo":
        sugo.megjelenit()
    elif lepes == "muvelet":
        muvelet.megjelenit(fd)
    elif lepes == "munkadarab":
        munkadarab.megjelenit(fd, gy)
    elif lepes == "eltartam":
        eltartam.megjelenit(fd, gy)
    elif lepes == "koltseg":
        koltseg.megjelenit(fd)
    elif lepes == "eredmeny":
        eredmeny.megjelenit(fd)
except Exception as hiba:          # H2: a felhasználó soha ne kapjon nyers tracebacket
    if vezerlo_kivetel(hiba):
        raise
    hiba_doboz(ertelmez(hiba), lepes, "Ez a lépés nem jeleníthető meg.")
try:
    oldalsav(fd, gy)
except Exception as hiba:
    if vezerlo_kivetel(hiba):
        raise
    st.sidebar.error("Az oldalsáv nem jeleníthető meg: " + ertelmez(hiba)["uzenet"])
