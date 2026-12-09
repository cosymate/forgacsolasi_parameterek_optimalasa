"""Munkamenet-szintű műveletek (gomb-visszahívások): új feladat, példa és JSON betöltése, műveletválasztás."""
from __future__ import annotations

import streamlit as st

from forgacs_opt.sablonok import feladat_sablon
from forgacs_opt.peldak import pelda

from .allapot import betoltheto, get, seged_beallit, seged_sor, seged_torol, sablon_kod, ures_feladat
from .komponensek.mezok import ugrik

URES_ALTALANOS = {"valtozok": [{"nev": "vc", "egyseg": "m/min", "min": None, "max": None},
                               {"nev": "f", "egyseg": "mm/ford", "min": None, "max": None}],
                  "segedmennyisegek": [], "foido_keplet": None, "foido_eredeti": None, "korlat_kepletek": []}


def inicializal():
    ss = st.session_state
    if "feladat" not in ss:
        ss["feladat"] = ures_feladat()
        ss["lepes"] = "kezdo"
        ss["latott"] = set()
        ss["v"] = 0
        ss["ptv"] = 0


def _uj_allapot(fd, lepes):
    ss = st.session_state
    ss["feladat"] = fd
    ss["v"] = ss.get("v", 0) + 1
    ss.pop("eredm", None)
    ss.pop("pt_alap", None)
    ss["latott"] = set()
    ugrik(lepes)


def uj_feladat():
    _uj_allapot(ures_feladat(), "muvelet")


def pelda_betoltese(nev: str):
    from .definiciok import LEPES_KODOK
    _uj_allapot(betoltheto(pelda(nev)), "eredmeny")
    st.session_state["latott"] = set(LEPES_KODOK)


def json_betoltese(d: dict):
    from .definiciok import LEPES_KODOK
    _uj_allapot(betoltheto(d), "muvelet")
    st.session_state["latott"] = set(LEPES_KODOK)


def _frissit():
    st.session_state["v"] = st.session_state.get("v", 0) + 1
    st.session_state.pop("pt_alap", None)
    st.session_state.pop("eredm", None)


def sablon_betoltese(kod: str):
    """[NEM A FELÜLETEN, 2026-10-28: a sablonválasztó kikerült – a program a felhasználó saját képleteire épül; a
    függvény a tesztek kitöltő segédje maradt.] A sablon kitölti a döntési változókat, a segédmennyiségeket és a
    főidő-képletet (minden szerkeszthető). „ures”: két üres változósor, képlet nélkül."""
    fd = st.session_state["feladat"]
    regi = [v.get("nev") for v in get(fd, "geometria.valtozok", []) or []]
    if kod == "ures":
        g = {k: (list(map(dict, v)) if isinstance(v, list) else v) for k, v in URES_ALTALANOS.items()}
        g["sablon"] = None
    else:
        g = feladat_sablon(kod)
        g["foido_eredeti"] = g["foido_keplet"]
        # a már megadott, azonos nevű segédmennyiségek értéke megmarad (pl. sablonváltáskor D, L)
        for s in g["segedmennyisegek"]:
            r = next((x for x in get(fd, "geometria.segedmennyisegek", []) or [] if x.get("nev") == s["nev"]), None)
            if r is not None and r.get("ertek") is not None:
                s["ertek"] = r["ertek"]
    fd["muveletelem"] = "egyeni"
    fd["geometria"] = g
    fd["felulet"]["korlatok"] = {k: v for k, v in fd["felulet"].get("korlatok", {}).items() if k == "eltartam_tartomany"}
    fd["felulet"]["pt_hibak"] = []
    fd["gep"], fd["szerszam"] = {}, {}
    if [v.get("nev") for v in g["valtozok"]] != regi:      # más változók → a korábbi éltartam-adat nem illik
        fd["eltartam"] = {"mod": None, "pontok": [], "modell": "auto"}
    _frissit()


def korlat_hozzaadasa(tipus: str):
    """2. lépés: korlátképlet hozzáadása sablonból (a hozzá kellő állandók üresen, a felület kötelezőként kéri)."""
    from forgacs_opt.sablonok import korlat_sablon
    fd = st.session_state["feladat"]
    g = fd["geometria"]
    kk = g.setdefault("korlat_kepletek", [])
    if tipus == "sajat":
        kk.append({"nev": None, "eredeti": None, "keplet": None, "min": None, "max": None})
    else:
        ra = "seco" if tipus == "erdesseg_seco" else "geometriai"
        k, seg = korlat_sablon(sablon_kod(fd) or "hosszesztergalas", "erdesseg" if tipus.startswith("erdesseg") else tipus,
                               {"ra_modell": ra})
        for s in seg:
            if seged_sor(fd, s["nev"]) is None:
                seged_beallit(fd, s["nev"], s.get("ertek") if s["nev"] in ("Kg", "gamma0") else None, s.get("egyseg", ""))
        for x in k:
            kk.append({"nev": x["nev"], "keplet": x["keplet"], "eredeti": x["keplet"], "min": None, "max": None})
    _frissit()


def korlat_peldabol(nev: str, keplet: str):
    """2. lépés: mintaképlet beszúrása új korlátsorként (a határt és a képletben szereplő adatokat a felhasználó adja)."""
    fd = st.session_state["feladat"]
    fd["geometria"].setdefault("korlat_kepletek", []).append(
        {"nev": nev, "keplet": keplet, "eredeti": keplet, "min": None, "max": None})
    # D8/1: a homlokszög alapértéke 0 (nincs korrekció) – ne legyen kötelezően kitöltendő
    if "gamma0" in keplet and seged_sor(fd, "gamma0") is None:
        seged_beallit(fd, "gamma0", 0.0, "°")
    st.session_state["minta_nyitva"] = True
    _frissit()


def modellalkotas_valasztasa(mod: str):
    """3. lépés, pontok: „Modellillesztés (alap)” vagy „Szimbolikus regresszió” (SZ-TERV)."""
    st.session_state["feladat"]["eltartam"]["modellalkotas"] = mod
    st.session_state.pop("eredm", None)


def szimbolikus_atvetele(program: str, doboz: dict):
    """A szimbolikus regresszió képlete átvéve a „Saját képletem van” útra (a pontok doboza az érvényességi tartomány);
    onnan szerkeszthető."""
    fd = st.session_state["feladat"]
    fd["eltartam"] = {"mod": "keplet", "keplet_eredeti": program, "keplet": program, "modell": "auto",
                      "doboz": {k: [float(v[0]), float(v[1])] for k, v in doboz.items()},
                      "pontok": fd["eltartam"].get("pontok", []), "modellalkotas": fd["eltartam"].get("modellalkotas")}
    fd["felulet"]["keplet_nevek"], fd["felulet"]["keplet_szamok"] = {}, {}
    _frissit()


def he_beallitasa(r_eps, kr):
    """3. lépés, Colding-modell: rε és κr megadásával a he (Woxén) képletes segédmennyiség bekerül; üresen kikerül."""
    from forgacs_opt.sablonok import he_keplet
    fd = st.session_state["feladat"]
    if r_eps and kr:
        seged_beallit(fd, "r_eps", float(r_eps), "mm")
        seged_beallit(fd, "kr", float(kr), "°")
        h = he_keplet()
        seged_torol(fd, "he")
        fd["geometria"]["segedmennyisegek"].append({**h, "eredeti": h["keplet"]})
    else:
        seged_torol(fd, "he")
    _frissit()