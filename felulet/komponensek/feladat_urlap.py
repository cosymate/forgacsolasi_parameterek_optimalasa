"""Az általános séma űrlapja (R-terv R1; E-terv E.5): döntési változók, segédmennyiségek (állandók és képletesek), főidő-
képlet – a felhasználó saját képletei (a felületen nincs sablonválasztó, 2026-10-28)."""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import streamlit as st

from forgacs_opt.kepletatalakito import atalakit
from forgacs_opt.kepletertelmezo import KepletHiba

from ..allapot import get, kepletes, seged_csoportok, set_, ures
from .kepletszerkeszto import kepletszerkeszto
from .mezok import cimke, kulcs


def torol(lista_ut, i):
    fd = st.session_state["feladat"]
    get(fd, lista_ut).pop(i)
    st.session_state["v"] = st.session_state.get("v", 0) + 1


def uj_sor(lista_ut, sor):
    fd = st.session_state["feladat"]
    lista = get(fd, lista_ut) or []
    lista.append(dict(sor))
    set_(fd, lista_ut, lista)
    st.session_state["v"] = st.session_state.get("v", 0) + 1


def szoveg(sor, kk, c, k, kotelezo=False, sugo=None, pelda=""):
    x = st.text_input(cimke(c, kotelezo=kotelezo), value=sor.get(kk) or "", key=kulcs(k),
                      label_visibility="collapsed", placeholder=pelda or ("kötelező" if kotelezo else ""), help=sugo)
    sor[kk] = x.strip() or None


def szamcella(sor, kk, k, kotelezo=True, sugo=None):
    v = sor.get(kk)
    x = st.number_input("érték", value=None if v is None else float(v), key=kulcs(k), format="%g", step=None,
                        label_visibility="collapsed", placeholder="kötelező" if kotelezo else "", help=sugo)
    sor[kk] = x


def fejsor(cimkek, aranyok):
    for col, c in zip(st.columns(aranyok), cimkek):
        col.caption(c)


def keplet_cella(sor, k, kotelezo=True):
    """Képlet szövegmezőben (program-alak, tizedesvessző is); a feldolgozott alak a „keplet” kulcsba kerül."""
    szoveg(sor, "eredeti", "Képlet", k, kotelezo)
    sor["keplet"] = None
    if sor.get("eredeti"):
        try:
            sor["keplet"] = atalakit(sor["eredeti"])[0]
        except KepletHiba as hiba:
            st.caption(f":red[{hiba}]")


def valtozok_urlap(fd):
    g = fd["geometria"]
    from forgacs_opt.optimum import N_TESZTELT
    st.markdown("**Döntési változók** :gray[– ezek értékét keresi a program a megadott tartományon belül "
                f"(legalább 1; {N_TESZTELT} változóig ellenőrzött)]")
    ar = [1.2, 1.2, 1, 1, 0.35]
    fejsor([":red[\\*] Név", "Egység", ":red[\\*] Legkisebb", ":red[\\*] Legnagyobb", ""], ar)
    for i, v in enumerate(g.setdefault("valtozok", [])):
        c = st.columns(ar)
        with c[0]: szoveg(v, "nev", "Név", f"av_nev_{i}", True, pelda="pl. vc",
                          sugo="Rövid név, a képletekben így hivatkozol rá. A vc (vágósebesség), f (előtolás), fz "
                               "(fogankénti előtolás) és ap (fogásmélység) nevet a program felismeri (gyártói adatok, "
                               "Colding-modell).")
        with c[1]: szoveg(v, "egyseg", "Egység", f"av_egy_{i}", pelda="pl. m/min")
        with c[2]: szamcella(v, "min", f"av_min_{i}")
        with c[3]: szamcella(v, "max", f"av_max_{i}")
        c[4].button("✕", key=kulcs(f"av_del_{i}"), on_click=torol, args=("geometria.valtozok", i), help="Sor törlése",
                    disabled=len(g["valtozok"]) <= 1)
    st.button("+ változó", on_click=uj_sor, args=("geometria.valtozok", {"nev": None, "egyseg": None, "min": None,
                                                                          "max": None}), key=kulcs("av_uj"))
    if len(g["valtozok"]) > N_TESZTELT:                  # V-2: felső korlát nincs, a tesztelt tartomány fölött figyelmeztetés
        st.caption(f":orange[{len(g['valtozok'])} döntési változó: a program {N_TESZTELT} változóig ellenőrzött, a keresés "
                   "eredménye kevésbé megbízható; a pontokból épített modellhez is sok pont kell.]")
    fo_valaszto(fd)


def fo_valaszto(fd):
    """D4 (S58): a fő, sebesség jellegű változó kijelölése – csak ha legalább két elnevezett változó van. Alapérték: a „vc”,
    ha van, különben az első. „vc” mellett a választás csak akkor kerül a feladatba, ha eltér a „vc”-től; „vc” nélkül
    minden kijelölés (az első változóé is) bekerül, mert a D6 szerint a Colding-jelöltet a kijelölés engedi."""
    from forgacs_opt.eltartam.modell import fo_valtozo
    from ..allapot import fo_valtozo_ervenyes
    nevek = [v["nev"] for v in fd["geometria"].get("valtozok") or [] if v.get("nev")]
    el = fd.setdefault("eltartam", {})
    if len(nevek) < 2:
        el.pop("fo_valtozo", None)
        return
    alap = fo_valtozo(nevek)[0]
    sugo = ("Ennek mentén fut a pontokból épített szakaszos modell, a görbültségi próba és az „éltartam nő a sebességgel” "
            "ellenőrzés. Alapból a „vc”, ha van, különben az első döntési változó. A Colding-összefüggés csak kijelölt "
            "vagy „vc” nevű fő változóval jelölt.")
    if "vc" in nevek:
        jelenlegi = fo_valtozo_ervenyes(fd) or alap
        valasz = st.selectbox("Fő (sebesség jellegű) változó", nevek, index=nevek.index(jelenlegi),
                              key=kulcs("fo_valtozo"), help=sugo)
        if valasz == alap:
            el.pop("fo_valtozo", None)
        else:
            el["fo_valtozo"] = valasz
        return
    # D6: „vc” nélkül a kijelölés tudatos döntés (a Colding-jelöltet ez engedi) – üres indulás, nem az első változó
    jelenlegi = fo_valtozo_ervenyes(fd)
    valasz = st.selectbox("Fő (sebesség jellegű) változó", nevek,
                          index=nevek.index(jelenlegi) if jelenlegi else None, key=kulcs("fo_valtozo"),
                          placeholder=f"nincs kijelölve – az első változó ({alap})", help=sugo)
    if valasz is None:
        el.pop("fo_valtozo", None)
    else:
        el["fo_valtozo"] = valasz


def allandok_urlap(fd, nevek: Optional[Iterable[str]] = None, cim: str = "Segédmennyiségek", kulcs_elotag="as",
                   uj: bool = True, eltartam_oszlop: bool = True):
    """Állandó segédmennyiségek táblája (név, egység, érték, „az éltartamban is”); `nevek`: csak ezek a sorok."""
    sg = fd["geometria"].setdefault("segedmennyisegek", [])
    sorok = [(i, s) for i, s in enumerate(sg) if not kepletes(s) and (nevek is None or s.get("nev") in nevek)]
    ar = [1.0, 1.6, 0.9, 1.0, 0.9, 0.35] if eltartam_oszlop else [1.0, 1.6, 0.9, 1.0, 0.35]
    if sorok:
        fejsor([":red[\\*] Név", "Megnevezés", "Egység", ":red[\\*] Érték"] + (["Az éltartamban is"] if eltartam_oszlop else [])
               + [""], ar)
    for i, s in sorok:
        c = st.columns(ar)
        with c[0]: szoveg(s, "nev", "Név", f"{kulcs_elotag}_nev_{i}", True)
        with c[1]: szoveg(s, "cimke", "Megnevezés", f"{kulcs_elotag}_cim_{i}", sugo=s.get("sugo") or None)
        with c[2]: szoveg(s, "egyseg", "Egység", f"{kulcs_elotag}_egy_{i}")
        with c[3]: szamcella(s, "ertek", f"{kulcs_elotag}_ert_{i}", sugo=s.get("sugo") or None)
        if eltartam_oszlop:
            s["eltartam"] = c[4].checkbox("éltartamban", value=bool(s.get("eltartam")), key=kulcs(f"{kulcs_elotag}_elt_{i}"),
                                          label_visibility="collapsed",
                                          help="Ha bejelölöd, a pontokban és az éltartam-képletben is szerepelhet (pl. ap).")
        c[-1].button("✕", key=kulcs(f"{kulcs_elotag}_del_{i}"), on_click=torol, args=("geometria.segedmennyisegek", i))
    if uj:
        st.button("+ segédmennyiség", on_click=uj_sor, key=kulcs(f"{kulcs_elotag}_uj"),
                  args=("geometria.segedmennyisegek", {"nev": None, "egyseg": None, "ertek": None, "eltartam": False}))


def kepletes_urlap(fd):
    """Képlettel megadott (származtatott) segédmennyiségek, pl. n = 1000*vc/(pi*D); a he (Colding) a 3. lépésben."""
    sg = fd["geometria"].setdefault("segedmennyisegek", [])
    sorok = [(i, s) for i, s in enumerate(sg) if kepletes(s) and s.get("nev") != "he"]
    ar = [1.0, 0.9, 2.6, 0.35]
    if sorok:
        fejsor([":red[\\*] Név", "Egység", ":red[\\*] Képlet (a változókkal és a fenti állandókkal)", ""], ar)
    for i, s in sorok:
        c = st.columns(ar)
        with c[0]: szoveg(s, "nev", "Név", f"ak2_nev_{i}", True)
        with c[1]: szoveg(s, "egyseg", "Egység", f"ak2_egy_{i}")
        with c[2]:
            keplet_cella(s, f"ak2_kep_{i}")
            s["ertek"] = None
        c[3].button("✕", key=kulcs(f"ak2_del_{i}"), on_click=torol, args=("geometria.segedmennyisegek", i))
    st.button("+ képletes mennyiség", on_click=uj_sor, key=kulcs("ak2_uj"),
              help="Pl. fordulatszám n = 1000*vc/(pi*D) – a főidő- és a korlátképletekben névvel használható.",
              args=("geometria.segedmennyisegek", {"nev": None, "egyseg": None, "ertek": None, "keplet": None,
                                                   "eredeti": None, "kepletes": True, "eltartam": False}))


def foido_urlap(fd):
    g = fd["geometria"]
    sg = g.get("segedmennyisegek") or []
    nevek = [v["nev"] for v in g.get("valtozok") or [] if v.get("nev")] + [s["nev"] for s in sg if s.get("nev")]
    minta = {v["nev"]: float(np.sqrt(v["min"] * v["max"])) for v in g.get("valtozok") or []
             if v.get("nev") and not ures(v.get("min")) and not ures(v.get("max")) and v["min"] > 0 and v["max"] > 0}
    minta.update({s["nev"]: s["ertek"] for s in sg if s.get("nev") and not ures(s.get("ertek"))})
    st.markdown("**Főidő** :gray[– egy műveletelem forgácsolási ideje a változók és a segédmennyiségek függvényében]")
    kepletszerkeszto(fd, "geometria.foido_eredeti", "geometria.foido_keplet", "felulet.foido_nevek", "felulet.foido_szamok",
                     nevek, "foido", "Főidő-képlet t_g [min]",
                     "pl. t_g = pi*D*L/(1000*vc*f)  vagy  t_g=\\frac{\\pi D L}{1000 v_c f}", minta=minta, minta_nev="t_g")


def feladat_urlap(fd):
    """Az 1. lépés teljes űrlapja: változók, a feladat állandói, képletes mennyiségek (lenyílóban), főidő-képlet."""
    valtozok_urlap(fd)
    csop = seged_csoportok(fd)
    st.markdown("**Segédmennyiségek** :gray[– állandó adatok, a képletekben névvel használhatók (pl. átmérő D, hossz L)]")
    allandok_urlap(fd, csop["feladat"] + [None])        # None: a most felvett, még névtelen sor is látszik
    kep = [s for s in fd["geometria"].get("segedmennyisegek") or [] if kepletes(s) and s.get("nev") != "he"]
    with st.expander(f"Képletes mennyiségek :gray[(opcionális – pl. fordulatszám) – {len(kep)} db]", expanded=bool(kep)):
        kepletes_urlap(fd)
    foido_urlap(fd)
