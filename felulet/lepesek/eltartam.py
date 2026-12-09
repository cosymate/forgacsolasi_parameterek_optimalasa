"""3. lépés – Éltartam (E.3, E.4; 2026-10-28: két út – a program a felhasználó saját pontjaira vagy saját képletére
épül): pontok (a program modellt épít belőlük) vagy saját képlet (képletszerkesztő; a Taylor-típusú képlet is így adható
meg). Alul élő összefoglaló."""
from __future__ import annotations

import numpy as np
import streamlit as st

from ..allapot import dontesi_valtozok, eltartam_valtozok, geom_ertekek, get, keplet_valtozok, seged_ertek, ures, van_he
from ..definiciok import VALTOZO_NEV
from ..komponensek import osszefoglalo
from ..komponensek.kepletszerkeszto import kepletszerkeszto
from ..komponensek.kotelezo import hianyzo
from ..komponensek.mezok import cimke, egysegjel, fejlec, hianylista, kulcs, lab, ugrik
from ..komponensek.ponttabla import ponttabla_szerkeszto
from ..vezerles import he_beallitasa, modellalkotas_valasztasa, szimbolikus_atvetele

MODOK = (("pontok", "Saját mérési pontjaim vannak", "mért, katalógusból vett vagy üzemi éltartam-adatok – a program "
                                                    "modellt épít belőlük"),
         ("keplet", "Saját képletem van", "éltartam-összefüggés ismert állandókkal (pl. Taylor) – Wordből is "
                                          "bemásolható"))


def _mod(m):
    fd = st.session_state["feladat"]
    if fd["eltartam"].get("mod") != m:
        fd["eltartam"]["mod"] = m
        st.session_state.pop("pt_alap", None)


def _doboz(fd, valt, felirat="Érvényességi tartomány"):
    """Az összefüggés érvényességi tartománya változónként (min–max) – erősen ajánlott."""
    d = fd["eltartam"].setdefault("doboz", {})
    st.markdown(f"**{felirat}** :gray[(erősen ajánlott – ezen kívül a program nem javasol beállítást)]")
    cols = st.columns(max(4, 2 * len(valt)))
    egyseg = {v.nev: v.egyseg for v in dontesi_valtozok(fd)}
    for i, v in enumerate(valt):
        lo, hi = (d.get(v) or [None, None])[:2]
        e = egysegjel(egyseg.get(v) or VALTOZO_NEV.get(v, (v, ""))[1])
        lo = cols[2 * i].number_input(f"{v} legkisebb{e}", value=lo, format="%g", step=None, key=kulcs(f"db_{v}_lo"),
                                      placeholder="")
        hi = cols[2 * i + 1].number_input(f"{v} legnagyobb{e}", value=hi, format="%g", step=None, key=kulcs(f"db_{v}_hi"),
                                          placeholder="")
        d[v] = [lo, hi]
    if all(ures((d.get(v) or [None])[0]) for v in valt):
        st.caption(":orange[Tartomány nélkül a program bárhová extrapolál.]")


def _elotolas(fd):
    return "fz" if "fz" in [v.get("nev") for v in get(fd, "geometria.valtozok", []) or []] else "f"


def _colding_urlap(fd):
    """Colding-modell (opcionális): a he (Woxén) képlete rε és κr megadásával kerül a feladatba (R-terv: a Colding csak
    akkor jelölt, ha a he képlete meg van adva). Csak ha az előtolás (f) és a fogásmélység (ap) is szerepel."""
    if not ({"f", "ap"} <= set(eltartam_valtozok(fd)) or ("f" in eltartam_valtozok(fd) and "ap" in geom_ertekek(fd))):
        return
    van = van_he(fd)
    with st.expander("Colding-modell :gray[(opcionális – az egyenértékű forgácsvastagsággal; ehhez rε és κr kell)]"
                     + (" ✓" if van else "")):
        c = st.columns([1, 1, 1.2], vertical_alignment="bottom")
        r = c[0].number_input(cimke("Lapka: csúcssugár rε", "mm", kotelezo=False), value=seged_ertek(fd, "r_eps"),
                              format="%g", step=None, key=kulcs("he_reps"), placeholder="",
                              help="A lapka jelöléséből (pl. CNMG 12 04 08 → 0,8 mm).")
        k = c[1].number_input(cimke("Főél-elhelyezési szög κr", "°", kotelezo=False), value=seged_ertek(fd, "kr"),
                              format="%g", step=None, key=kulcs("he_kr"), placeholder="",
                              help="A késtartó jelölésének 3. betűje (ISO 5608), pl. DCLNR: L → 95°.")
        c[2].button("he-képlet " + ("frissítése" if van else "hozzáadása"), on_click=he_beallitasa, args=(r, k),
                    disabled=not (r and k), key=kulcs("he_gomb"))
        if van:
            st.caption("he = ap·f / ((ap − rε(1 − cos κr))/sin κr + κr·rε + f/2) – Woxén (Johansson 2019, 36. o.); "
                       "a Colding-modell így jelölt a modellválasztásban.")


def _keplet(fd):
    valt = keplet_valtozok(fd)
    d = fd["eltartam"].get("doboz") or {}
    minta = {v: float(np.sqrt(d[v][0] * d[v][1])) for v in d if d[v] and None not in d[v][:2] and d[v][0] > 0}
    minta.update({k: v for k, v in geom_ertekek(fd).items() if k in valt and k not in minta})
    kepletszerkeszto(fd, "eltartam.keplet_eredeti", "eltartam.keplet", "felulet.keplet_nevek", "felulet.keplet_szamok", valt,
                     "kepl", "Éltartam-képlet T [min]", "pl. T = (422/(vc*f^0,6))^(1/0,288)   vagy   T=\\frac{C_v^{1/m}}{v_c^{1/m} f^{y_v/m}}",
                     minta=minta if minta else None)
    dv = [v.nev for v in dontesi_valtozok(fd)] or ["vc", _elotolas(fd)]
    _doboz(fd, dv)


def ervenyes_pontszam(fd) -> int:
    return sum(1 for p in fd["eltartam"].get("pontok") or [] if not ures(p.get("T")) and p.get("hasznal", True) is not False)


def _modellalkotas(fd):
    """A pontokból kétféle modellalkotás (SZ-TERV): ismert alakú modellek illesztése (alap) vagy szabad szimbolikus
    regresszió – az utóbbi csak sok pontnál választható."""
    from forgacs_opt.modellalkotas.szimbolikus import SZ_AJANLOTT_PONT, SZ_MIN_PONT
    akt = fd["eltartam"].get("modellalkotas") or "alap"
    n = ervenyes_pontszam(fd)
    if n < 2 and akt == "alap":            # amíg modell sem építhető, a választó csak zaj volna (2026-11-10)
        return
    tilt = n < SZ_MIN_PONT and akt != "szimbolikus"
    c = st.columns(2)
    c[0].button(("✓ " if akt == "alap" else "") + "Modellillesztés (alap)", key="ma_alap", on_click=modellalkotas_valasztasa,
                args=("alap",), type="primary" if akt == "alap" else "secondary", width="stretch",
                help="Ismert alakú modellek (Taylor-típusú, szakaszos Taylor, Colding, Gauss-folyamat); a kihagyásos próba "
                     "választ közülük. Néhány ponttól működik.")
    c[1].button(("✓ " if akt == "szimbolikus" else "") + "Szimbolikus regresszió (sok pontnál)", key="ma_szimb",
                on_click=modellalkotas_valasztasa, args=("szimbolikus",), disabled=tilt,
                type="primary" if akt == "szimbolikus" else "secondary", width="stretch",
                help="A program genetikus programozással magát a képletalakot is keresi; a jelölt képleteket "
                     "kereszt-validált hiba szerint rangsorolja (egyenlő hibánál az egyszerűbb nyer). Ha a képlet a "
                     "félretett pontokon nem érdemben pontosabb a Taylor-típusú modellnél, azzal számol. "
                     f"Legalább {SZ_MIN_PONT}, inkább {SZ_AJANLOTT_PONT}+ pont kell.")
    if tilt:
        c[1].caption(f"Legalább {SZ_MIN_PONT} érvényes pont kell (most {n}) – kevesebből a képlet alakja nem "
                     "választható ki megbízhatóan.")
    elif akt == "szimbolikus":
        c[1].caption("A képletkeresés (a stabilitásvizsgálattal) fél–egy perc." + (f" {SZ_AJANLOTT_PONT}+ pont ajánlott "
                                                                                  f"(most {n})." if n < SZ_AJANLOTT_PONT else ""))


def _szimbolikus_kiiras(fd, e):
    """A szimbolikus regresszió képlete szedve + átvétel a „Saját képletem van” útra."""
    sz = (e or {}).get("szimbolikus")
    if not sz:
        return
    st.latex(sz["keplet"]["latex"])
    st.button("Képlet átvétele a „Saját képletem van” útra", key="szimb_atvetel", on_click=szimbolikus_atvetele,
              args=(sz["keplet"]["program"], sz["doboz"]),
              help="A képlet a képletszerkesztőbe kerül (ott szerkeszthető); érvényességi tartománya a pontok min–max "
                   "doboza. A pontok megmaradnak – visszaválthatsz.")


def megjelenit(fd, gy):
    hely = fejlec("eltartam")
    if not dontesi_valtozok(fd):
        # a ponttábla oszlopai és a képlet változói az 1. lépés döntési változóiból jönnek (2026-10-28: üres indulás)
        st.warning("Előbb add meg az 1. lépésben a döntési változókat (névvel és tartománnyal) – a ponttábla oszlopai "
                   "és az éltartam-képlet változói ezekből lesznek.")
        st.button("Ugrás az 1. lépéshez", on_click=ugrik, args=("muvelet",), key="eltartam_ugras_1")
        lab(fd, "eltartam", hianylista(hely, fd, "eltartam"))
        return
    st.markdown("**Mit tudsz a szerszám éltartamáról?**")
    mod = fd["eltartam"].get("mod")
    for col, (m, cim, mondat) in zip(st.columns(2), MODOK):
        with col.container(border=True):
            st.button(("✓ " if mod == m else "") + cim, key=f"mod_{m}", on_click=_mod, args=(m,),
                      type="primary" if mod == m else "secondary", width="stretch")
            st.caption(mondat)
    if mod == "pontok":
        ponttabla_szerkeszto(fd, gy)
        _modellalkotas(fd)
    elif mod == "keplet":
        _keplet(fd)
    if mod in ("pontok", "keplet"):
        _colding_urlap(fd)
    fd["felulet"]["modell_hiba"] = None
    kepl_hibas = mod == "keplet" and not fd["eltartam"].get("keplet")      # az ok már a képletmező alatt látszik
    if mod and not hianyzo(fd, "eltartam") and not kepl_hibas:
        e = osszefoglalo.megjelenit(fd)
        if (e or {}).get("hiba"):                   # F13: amíg nem építhető modell, a „Tovább” tiltott (kotelezo.hibak)
            fd["felulet"]["modell_hiba"] = e["hiba"]["uzenet"]
        elif mod == "pontok":
            _szimbolikus_kiiras(fd, e)
    lab(fd, "eltartam", hianylista(hely, fd, "eltartam"))
