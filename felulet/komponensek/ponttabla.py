"""Egyszerűsített ponttábla (E-terv E.4; 2026-10-28): alapból a változók, „Éltartam T [min]” és a forrás; a többi a
„Több oszlop” kapcsoló mögött (a rejtett oszlopok adata megmarad). Hozzáadás gyártói katalógusból vagy kézzel; a CSV
letöltése és feltöltése jól látható gombokkal (a darab/él bevitel kikerült: a program műveletelemre optimál, az
éltartam mindig perc)."""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from forgacs_opt.eltartam.pontok import forras_cimke, katalogusbol, szarmaztatott

from ..allapot import (TABLA_OSZLOPOK, dontesi_valtozok, eltartam_valtozok, geom_ertekek, get, ponttabla,
                       seged_ertek, set_, szamszoveg, tabla_ertelmez, ures)
from ..definiciok import ANYAG_JAVASLAT, ANYAGOK, FORRAS_PELDAK, VALTOZO_NEV
from .mezok import cimke, egysegjel, kulcs, szamfmt


def _ujratolt():
    st.session_state.pop("pt_alap", None)
    st.session_state["ptv"] = st.session_state.get("ptv", 0) + 1


def _hozzaad(fd, uj, uzenet=()):
    fd["eltartam"]["pontok"] = list(fd["eltartam"].get("pontok") or []) + list(uj)
    st.session_state["pt_uzenet"] = list(uzenet)
    _ujratolt()
    st.rerun()


def _egyseg(fd, v):
    """A változó egysége: az 1. lépésben megadott (döntési változónál vagy segédmennyiségnél), különben a szokásos."""
    for s in [*(get(fd, "geometria.valtozok", []) or []), *(get(fd, "geometria.segedmennyisegek", []) or [])]:
        if s.get("nev") == v and s.get("egyseg"):
            return s["egyseg"]
    return VALTOZO_NEV.get(v, (v, ""))[1]


def _katalogus(fd, gy):
    if gy is None:
        st.info("Nincs importált gyártói adat (python -m forgacs_opt.gyartoi_import).")
        return
    anyag = st.selectbox("Munkadarab anyaga", ANYAGOK, index=ANYAGOK.index(fd["anyag"]) if fd.get("anyag") in ANYAGOK else None,
                         placeholder="válassz…", key=kulcs("gy_anyag"))
    fd["anyag"] = anyag
    gyarto = st.selectbox("Gyártó", gy.lehetosegek("gyarto"), index=None, placeholder="válassz…", key=kulcs("gy_gyarto"))
    if gyarto is None:
        return
    opc = gy.lehetosegek("anyagcsoport", gyarto=gyarto)
    jav = ANYAG_JAVASLAT.get(anyag, {}).get(gyarto)
    idx = next((i for i, o in enumerate(opc) if jav and jav in o), None)
    anyagcsop = st.selectbox("Anyagcsoport", opc, index=idx, placeholder="válassz…", key=kulcs(f"gy_ac_{gyarto}"),
                             help="A katalógus anyagcsoportja (Sandvik CMC, Seco SMG).")
    if anyagcsop is None:
        return
    if jav and jav not in anyagcsop:
        st.warning(f"A választott anyagcsoport nem a(z) {anyag} csoportja (javasolt: {jav}).")
    lapka = st.selectbox("Lapka", gy.lehetosegek("lapka", gyarto=gyarto, anyagcsoport=anyagcsop), index=None,
                         placeholder="válassz…", key=kulcs(f"gy_l_{gyarto}_{anyagcsop}"))
    if lapka is None:
        return
    minoseg = st.selectbox("Lapkaminőség", gy.lehetosegek("minoseg", gyarto=gyarto, anyagcsoport=anyagcsop, lapka=lapka),
                           index=None, placeholder="válassz…", key=kulcs(f"gy_m_{lapka}"))
    if minoseg is None:
        return
    sorok = gy.szures(gyarto=gyarto, anyagcsoport=anyagcsop, lapka=lapka, minoseg=minoseg)
    sorok = sorok[sorok["hasznal"]] if "hasznal" in sorok else sorok
    n = len(sorok)
    st.caption(f"{n} pont kerül a táblába ({sorok['forras_id'].iloc[0] if n else '–'}, "
               f"{', '.join(sorted({str(x) for x in sorok['pdf_oldal']}))}. o.)"
               + (" – egy pont a modellhez kevés, adj hozzá más forrásból is." if n == 1 else ""))
    if n and not bool(sorok["ellenorzott"].all()):
        st.caption("⚠ forrásoldalon nem ellenőrzött sor(ok)")
    # saját (nem katalógusból vett) éltartam-adat: minden nem katalógus-címkéjű pont (D5: szabad címke)
    sajat_T = {p.get("T") for p in fd["eltartam"].get("pontok", []) if not katalogusbol(p.get("forras"))}
    kit = st.toggle("Éltartam-kiterjesztés (10–60 min)", key=kulcs("gy_kit"),
                    help="A Sandvik-féle éltartam-korrekció (egyetlen táblázat minden anyagra és lapkára, m ≈ 0,26) erre a "
                         "lapkára is érvényesnek feltételezve. A származtatott pontok súlya 1 – a Súly oszlopban "
                         "átírható.")
    if kit:
        st.caption("Feltevés: a Sandvik-féle éltartam-korrekció (egyetlen táblázat minden anyagra és lapkára, m ≈ 0,26) "
                   "erre a lapkára is érvényes.")
        if len(sajat_T - {None}) >= 2:
            st.caption("Saját éltartam-adatod van – a korrekció helyett azt érdemes használni.")
    HB = st.number_input(cimke("Munkadarab keménysége", "HB", kotelezo=False), value=None, key=kulcs("gy_hb"),
                         help="Ha megadod, a vágósebesség a gyártói keménységi korrekcióval igazodik.")
    ablak = gy.lapka_ablak(lapka)
    atvesz = False
    if ablak:
        atvesz = st.checkbox("A lapka ajánlott ablaka korlátként", value=True, key=kulcs("gy_ab"), help=ablak["forras"])
    if st.button(f"Hozzáadás ({n} pont{' + származtatottak' if kit else ''})", type="primary", disabled=not n,
                 key=kulcs("gy_hozzaad")):
        try:
            p, u = gy.sorok_pontokka(sorok, ap=geom_ertekek(fd).get("ap"), kappa_r=seged_ertek(fd, "kr") or 95.0,
                                     kiterjesztes=kit, HB=HB)
        except ValueError as hiba:
            st.error(str(hiba))
            return
        if atvesz:                                   # a lapka ajánlott ablaka korlátképletként (R-terv: képletes korlát)
            kk = fd["geometria"].setdefault("korlat_kepletek", [])
            for kepl, lo, hi, nev in (("f", "f_min", "f_max", "előtolás"), ("ap", "ap_min", "ap_max", "fogásmélység")):
                if ablak.get(lo) is None and ablak.get(hi) is None:
                    continue
                if kepl == "ap" and "ap" not in geom_ertekek(fd):
                    continue
                kk[:] = [k for k in kk if not str(k.get("nev") or "").startswith(f"lapka: {nev}")]
                kk.append({"nev": f"lapka: {nev} ({ablak['forras']})", "keplet": kepl, "eredeti": kepl,
                           "min": ablak.get(lo), "max": ablak.get(hi)})
            st.session_state["v"] = st.session_state.get("v", 0) + 1
        _hozzaad(fd, p, u)


FORRAS_SUGO = ("Nem kötelező címke, hogy a pont honnan jött (pl. mérés, üzemi, katalógus). A számításra nem hat; ha "
               "legalább két különböző címke van, a program összeveti a címkék szerinti pontcsoportok szintjét, és szól, "
               "ha valamelyik csoport eltér (más lapka, más körülmény?).")


def _kezi(fd):
    x = {}
    for v in eltartam_valtozok(fd):
        alap = geom_ertekek(fd).get(v)
        x[v] = st.number_input(cimke(VALTOZO_NEV.get(v, (v,))[0].capitalize() + f" {v}", _egyseg(fd, v), kotelezo=alap is None),
                               value=None if alap is None else float(alap), key=kulcs(f"k_{v}"), format="%g",
                               placeholder="kötelező")
    T = st.number_input(cimke("Éltartam T", "min"), value=None, key=kulcs("k_T"), format="%g", placeholder="kötelező",
                        help="A forgácsolási idő az élcseréig. Üzemi tapasztalatnál: élenként legyártott darab × egy "
                             "művelet főideje.")
    forras = st.text_input("Forrás (nem kötelező)", key=kulcs("k_forras"), placeholder="pl. " + ", ".join(FORRAS_PELDAK[:3]),
                           help=FORRAS_SUGO)
    if st.button("Hozzáadás", key=kulcs("k_b"), disabled=T is None or any(v is None for v in x.values())):
        _hozzaad(fd, [{**x, "T": T, "forras": forras_cimke(forras), "suly": 1.0, "hasznal": True}])


def _csv_le(df):
    st.download_button("⬇ Letöltés (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "ponttabla.csv",
                       "text/csv", key=kulcs("csv_le"), width="stretch",
                       help="A ponttábla CSV-fájlként. Ugyanez a formátum tölthető vissza; Excelben is szerkeszthető. Üres "
                            "táblánál mintának jó (csak a fejléc).")


def _csv_fel(fd):
    st.caption("A „Letöltés (CSV)” gombbal kapott formátum (vessző- vagy pontosvessző-tagolás, tizedesvessző és -pont is "
               "jó). A feltöltött tábla a mostanit felülírja.")
    f = st.file_uploader("Ponttábla (CSV)", type=["csv"], key=kulcs("csv_fel"), label_visibility="collapsed")
    if f is not None and st.button("Betöltés a táblába", key=kulcs("csv_b"), type="primary"):
        valt = eltartam_valtozok(fd)
        try:
            uj = pd.read_csv(io.BytesIO(f.getvalue()), sep=None, engine="python", dtype=str, encoding="utf-8-sig")
        except Exception:
            st.error("A fájl nem olvasható CSV-ként. Mentsd „CSV UTF-8” formátumban (Excel: Mentés másként), és próbáld újra.")
            return
        hiany = [c for c in (*valt, "eltartam") if c not in uj.columns]
        if hiany:
            st.error(f"A CSV-ből hiányzó oszlop(ok): {', '.join(hiany)}. Elvárt oszlopok: {', '.join((*valt, *TABLA_OSZLOPOK))} "
                     "– a „Letöltés (CSV)” gombbal kapott fájl mintának használható.")
            return
        if "egyseg" in uj.columns and (uj["egyseg"].fillna("").str.strip() == "darab/él").any():
            st.error("A CSV-ben darab/él egységű éltartam is van (régi formátum). Az éltartamot percben add meg: "
                     "élenként legyártott darab × egy műveletelem főideje.")
            return
        r = tabla_ertelmez(uj.fillna(""), valt, geom_ertekek(fd))
        fd["eltartam"]["pontok"] = r["pontok"]
        st.session_state["pt_uzenet"] = [f"{len(r['pontok'])} pont betöltve."] + r["hibak"][:2]
        _ujratolt()
        st.rerun()


def ponttabla_szerkeszto(fd, gy):
    valt = eltartam_valtozok(fd)
    if "pt_alap" not in st.session_state:
        st.session_state["pt_alap"] = ponttabla(fd["eltartam"].get("pontok") or [], valt)
    alap = st.session_state["pt_alap"]
    st.caption("Minden sor egy beállítás és a hozzá tartozó éltartam (az élcseréig eltelt forgácsolási idő, percben). "
               "Új sort a tábla alján is felvehetsz; tizedesvessző és -pont is jó.")
    # egy sorban minden táblaművelet; a CSV-feltöltő ejtőzónája lenyíló gomb mögött (2026-11-10: a nagy, angol feliratú
    # ejtőzóna helyett – a gomb ugyanúgy látható, mint a letöltésé)
    c = st.columns([1.35, 0.9, 1.05, 1.05, 0.95])
    with c[0].popover("+ Gyártói katalógusból", width="stretch"):
        _katalogus(fd, gy)
    with c[1].popover("+ Kézzel", width="stretch"):
        _kezi(fd)
    with c[2]:
        _csv_le(alap)
    with c[3].popover("⬆ Feltöltés (CSV)", width="stretch"):
        _csv_fel(fd)
    tobb = c[4].toggle("Több oszlop", key="pt_tobb", on_change=_ujratolt,
                       help="Súly, eredeti adat, megjegyzés, használ-e.")
    geom = geom_ertekek(fd)
    # a számok szöveges cellákban: a szerkesztő így tizedesvesszőt és -pontot is elfogad (H1/F10); új sor alapjai (F11)
    # üres alapérték "" (nem None): különben az új sor cellája szürke „None” feliratot mutat
    cfg = {v: st.column_config.TextColumn(f"{v}{egysegjel(_egyseg(fd, v))}", default=szamszoveg(geom.get(v)),
                                          help=f"{VALTOZO_NEV.get(v, (v,))[0].capitalize()}; tizedesvessző és -pont is jó.")
           for v in valt}
    cfg.update(eltartam=st.column_config.TextColumn("Éltartam T [min]", default="",
                                                    help="Az élcseréig eltelt forgácsolási idő percben. Üzemi tapasztalatnál: "
                                                         "élenként legyártott darab × egy műveletelem főideje."),
               forras=st.column_config.TextColumn("Forrás", default="", help=FORRAS_SUGO),
               suly=st.column_config.TextColumn("Súly", default="1",
                                                help="A pont megbízhatósága (alap 1, a katalógusból származtatott "
                                                     "pontoké is). A súlyozott hiba ezzel számol."),
               eredeti=st.column_config.TextColumn("Eredeti adat"), megjegyzes=st.column_config.TextColumn("Megjegyzés"),
               hasznal=st.column_config.CheckboxColumn("Használ", default=True))
    rend = [*valt, "eltartam", "forras"] + (["suly", "eredeti", "megjegyzes", "hasznal"] if tobb else [])
    ed = st.data_editor(alap, num_rows="dynamic", column_config=cfg, column_order=rend, hide_index=True,
                        width="stretch", key=f"pt_{st.session_state.get('v', 0)}_{st.session_state.get('ptv', 0)}")
    r = tabla_ertelmez(ed, valt, geom)
    fd["eltartam"]["pontok"] = r["pontok"]
    fd["felulet"]["pt_hibak"] = r["hibak"]
    for h in r["hibak"][:3]:
        st.markdown(f":red[⚠ {h}]")
    for g in r["gyanus"][:3]:
        st.warning(g.replace(". sor", "\\. sor", 1), icon=":material/help:")   # „2. sor” ne legyen markdown-lista
    for u in st.session_state.pop("pt_uzenet", [])[:3]:
        st.info(u)