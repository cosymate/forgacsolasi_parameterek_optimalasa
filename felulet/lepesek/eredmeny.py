"""5. lépés – Eredmény (E.3, E.9): alapból két kártya (legolcsóbb, leggyorsabb) a megtakarítással és a „Miért ez?”
legfeljebb 3 mondatban; az ábrák és minden más a „Részletek” lenyílóban (a technológiai ablak teljes szélességben – K-terv,
2026-11-29), a haladó beállítások külön lenyílóban."""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st

from forgacs_opt.abrak_d import eltartam_abra, loo_abra, png as abra_png, technologiai_ablak
from forgacs_opt.eltartam.pontok import katalogusbol
from forgacs_opt.feladatleiro import betolt
from forgacs_opt.kimenet import eredmeny, json_ba

from ..allapot import feladat_json, get, tisztit
from ..definiciok import KORLAT_SZOVEG
from ..komponensek.hibakezeles import ertelmez, hiba_doboz, vezerlo_kivetel
from ..komponensek.mezok import fejlec, hianylista, kulcs, szamfmt

KARTYA = (("K_m", "Legolcsóbb", "legkisebb költség"), ("t_m", "Leggyorsabb", "legkisebb idő"))
# K-terv 5. pont: a megoldók és a célfüggvények megjelenített neve, a táblázatok pontossága (a JSON-kulcsok nem változnak)
MEGOLDO_NEV = {"ga": "GA", "pso": "PSO", "cellas": "cellás rács", "egzakt": "egzakt"}
CEL_OSZLOP = {"K_m": ("K_e, Ft", 2), "t_m": ("t_e, min", 3)}
KIUGRO_DB = 3                                         # K-terv 2. pont: a 3 legnagyobb kihagyásos maradék (S71)


def _igen(x) -> str:
    return "igen" if bool(x) else "nem"


def _oszlop(v) -> str:
    """Változó-oszlop „jel, mértékegység” alakban (K-terv 5. pont)."""
    return f"{v.nev}, {v.egyseg}" if v.egyseg and v.egyseg not in ("–", "-") else v.nev


def _ertek(x, kicsi=3, nagy=1) -> str:
    """Változóérték: 10 alatt 3, fölötte 1 tizedes, a fölösleges záró nullák nélkül (0,400 → 0,4; 330,0 → 330)."""
    s = szamfmt(x, nagy if abs(x) >= 10 else kicsi)
    return s.rstrip("0").rstrip(",") if "," in s else s


def _szazalek(x, tiz=1) -> str:
    return (f"{x:+.{tiz}f}").replace(".", ",").replace("-", "−")


def _kiugro_pontok(me, fel=None) -> pd.DataFrame | None:
    """K-terv 2. pont: a választott modell 3 legnagyobb kihagyásos (szimbolikus módban kereszt-validált) maradékú pontja
    (mért és kihagyással becsült T, eltérés); ha a pontnak van ismétlése (azonos beállítás), a pár(ok) mért éltartama is.
    Automatikus kizárás nincs – csak megmutatja (S71)."""
    t = me.tabla
    if "loo_maradek_lnT" not in t:
        return None
    e = t["loo_maradek_lnT"].to_numpy(float)
    jo = np.flatnonzero(np.isfinite(e))
    if not len(jo):
        return None
    sorrend = jo[np.argsort(-np.abs(e[jo]))][:KIUGRO_DB]
    valt = [k for k in me.valtozok if k in t]
    egys = {}
    if fel is not None:
        egys = {v.nev: v.egyseg for v in fel.muveletelem.valtozok}
        for s in (fel.geometria or {}).get("segedmennyisegek") or []:
            egys.setdefault(s.get("nev"), s.get("egyseg", ""))
    onev = lambda k: f"{k}, {egys[k]}" if egys.get(k) and egys[k] not in ("–", "-") else k
    X = t[valt].to_numpy(float) if valt else np.zeros((len(t), 0))
    sorok = []
    for i in sorrend:
        sor = {"sor a ponttáblában": int(t["id"].iloc[i]) if "id" in t else i + 1}
        for k in valt:
            sor[onev(k)] = _ertek(float(t[k].iloc[i]))
        T = float(t["T"].iloc[i])
        becs = T * np.exp(-e[i])                     # e = ln T_mért − ln T_jósolt
        sor["mért T, min"] = szamfmt(T, 2)
        sor["becsült T (kihagyással), min"] = szamfmt(becs, 2)
        sor["eltérés, %"] = _szazalek(100 * (becs / T - 1))
        par = [j for j in range(len(t)) if j != i and valt and np.allclose(X[j], X[i], rtol=1e-9, atol=0)]
        sor["ismétlés (azonos beállítás): mért T, min"] = ("; ".join(
            f"{szamfmt(float(t['T'].iloc[j]), 2)} ({int(t['id'].iloc[j]) if 'id' in t else j + 1}. sor)" for j in par)
            if par else "–")
        sorok.append(sor)
    return pd.DataFrame(sorok)


def _kulcs(fd) -> str:
    d = tisztit(fd)
    d.pop("felulet", None)
    return json.dumps(d, sort_keys=True, default=str)


def szamol(fd):
    with st.spinner("Modellalkotás és optimálás…"):
        try:
            fel, me, ref, mg, uz = betolt(tisztit(fd))
            from forgacs_opt.kimenet import modell_info
            e = eredmeny(fel, mg, ref, modell_info=modell_info(me))
            st.session_state["eredm"] = {"kulcs": _kulcs(fd), "fel": fel, "me": me, "e": e, "uz": uz}
            st.session_state.pop("eredm_hiba", None)
        except Exception as hiba:
            if vezerlo_kivetel(hiba):
                raise
            st.session_state.pop("eredm", None)
            st.session_state["eredm_hiba"] = ertelmez(hiba)


def nincs_megoldas(fel) -> Dict:
    """Miért nincs megengedett megoldás? (H2) – mondat + teendő + a javítás lépése, a diagnózis alapján."""
    from forgacs_opt.optimum import diagnozis
    d = diagnozis(fel)
    if d["uzenetek"]:
        return {"ismert": True, "lepes": "muvelet", "uzenet": " ".join(d["uzenetek"][:2]) + " Igazítsd a változó "
                "tartományát (1. lépés) az éltartam-adatokéhoz, vagy adj meg pontokat, illetve érvényességi tartományt "
                "ebben a tartományban (3. lépés)."}
    if d["modell_ervenytelen"]:
        return {"ismert": True, "lepes": "eltartam", "uzenet": "Az éltartam-összefüggés a keresési tartományban sehol nem "
                "ad értelmes (pozitív, véges) éltartamot. Ellenőrizd a képletet vagy a paramétereket (3. lépés)."}
    if d["sehol"]:
        nevek = ", ".join(dict.fromkeys(_korlat_nev(k, fel) for k in d["sehol"]))
        return {"ismert": True, "lepes": "munkadarab", "uzenet": f"Ez a korlát a keresési tartományban sehol nem teljesül: "
                f"{nevek}. Lazíts rajta, vagy kapcsold ki (2. lépés)."}
    szig = sorted(d["aranyok"].items(), key=lambda kv: kv[1])[:2]
    nevek = " és ".join(dict.fromkeys(_korlat_nev(k, fel) for k, _ in szig))
    return {"ismert": True, "lepes": "munkadarab", "uzenet": f"A korlátok külön-külön teljesíthetők, de együtt nem; a "
            f"legszigorúbbak: {nevek}. Lazíts valamelyiken (2. lépés)."}


def _korlat_nev(k: str, fel) -> str:
    if k.startswith("keplet_") and hasattr(fel.muveletelem, "korlat_nevek"):
        return "a(z) „" + fel.muveletelem.korlat_nevek(fel.geometria).get(k, k) + "” korlát"
    if k.startswith("doboz_"):
        return "a mért pontok tartománya"
    return KORLAT_SZOVEG.get(k, k)


def miert(fel, o: Dict) -> List[str]:
    """„Miért ez az eredmény?” – legfeljebb 3 mondat (aktív korlátok, megbízhatóság, mért tartomány)."""
    ki = []
    nevek = []
    for k in o["aktiv_korlatok"]:
        n = _korlat_nev(k, fel)
        if n not in nevek:
            nevek.append(n)
    hatar = [j.split(" ")[0] for j in o.get("jelzesek", []) if "határán" in j]
    if hatar:
        nevek.append("a mért adatok határa (" + ", ".join(hatar) + ")")
    if nevek:
        ki.append("Az optimumot " + " és ".join(nevek[:3]) + " határolja.")
    else:
        ki.append("Az optimum a korlátokon belül, a gépköltség és a szerszámköltség egyensúlyából adódik.")
    if "T_sav" in o:
        ki.append(f"Az éltartam becslése ±1 szórással {szamfmt(o['T_sav'][0], 1)}–{szamfmt(o['T_sav'][1], 1)} min.")
    elif fel.pontok is not None:
        ki.append("Az éltartam a pontokból illesztett modellből adódik; ennek nincs szórásbecslése (a kihagyásos hibát "
                  "a Részletek mutatja).")
    else:
        ki.append("Az éltartam a megadott összefüggésből adódik (a bizonytalanság nem ismert).")
    dobozon_kivul = any("tartományán kívül" in j for j in o.get("jelzesek", []))
    if dobozon_kivul:
        ki.append("Az optimum a mért pontok tartományán kívül esik – extrapolált, óvatosan kezelendő.")
    elif o.get("burkon_belul") is False:
        # változónként a mért tartományon belül van, de a pontok által közrefogott területen (konvex burok) kívül
        ki.append("Az optimum változónként a mért tartományon belül van, de ilyen értékpárosításra nincs mért pont a "
                  "közelben (a pontok által közrefogott területen kívül esik) – óvatosan kezelendő.")
    elif o.get("burkon_belul"):
        ki.append("Az optimum a mért pontok tartományán belül van.")
    elif not fel.eltartam.doboz:
        ki.append("Érvényességi tartomány nincs megadva – az extrapoláció nem ellenőrizhető.")
    # G6: mennyivel van kívül a mért tartományon (csak-jelzés módban fordulhat elő) – ez lesz a 3. mondat
    g6 = []
    for v in fel.muveletelem.valtozok:
        lo, hi = fel.eltartam.doboz.get(v.nev, (None, None))
        x = o.get(v.nev)
        if hi and x and x > hi * 1.005:
            g6.append(f"A javasolt {v.nev} = {szamfmt(x, 1)} {v.egyseg} {szamfmt(100 * (x / hi - 1), 0)} %-kal a legnagyobb "
                      f"mért érték ({szamfmt(hi, 1)}) fölött van.")
        elif lo and x and x < lo * 0.995:
            g6.append(f"A javasolt {v.nev} = {szamfmt(x, 1)} {v.egyseg} {szamfmt(100 * (1 - x / lo), 0)} %-kal a legkisebb "
                      f"mért érték ({szamfmt(lo, 1)}) alatt van.")
    return (ki[:2] + g6[:1]) if g6 else ki[:3]


def _kartya(col, fel, e, cel, cim, alcim):
    o = e["optimumok"][cel]
    with col.container(border=True):
        st.markdown(f"**{cim}** :gray[({alcim})]")
        if o is None:
            st.markdown(":red[Nincs megengedett megoldás – az okát lent látod.]")
            return
        r = e.get("referencia")
        dk = r["valtozas_pct"].get("K_m") if r and cel == "K_m" else None
        dt = r["valtozas_pct"].get("t_m") if r and cel == "t_m" else None
        m1, m2 = st.columns(2)
        m1.metric("Költség / műveletelem K_e", f"{szamfmt(o['K_m'])} Ft",
                  delta=None if dk is None else f"{dk:+.1f} % a jelenlegihez".replace(".", ","), delta_color="inverse")
        m2.metric("Idő / műveletelem t_e", f"{szamfmt(o['t_m'], 3)} min",
                  delta=None if dt is None else f"{dt:+.1f} % a jelenlegihez".replace(".", ","), delta_color="inverse")
        st.markdown(" · ".join(f"{v.nev} = **{szamfmt(o[v.nev], 1 if o[v.nev] >= 10 else 3)}** {v.egyseg}"
                               + (" :gray[(rögzítve)]" if v.nev in fel.rogzitett else "")
                               for v in fel.muveletelem.valtozok) + f" · T = **{szamfmt(o['T'], 1)}** min")
        # a kiegészítő sorok EGY feliratban (kisebb térköz – az oldal férjen el 1366×768-on)
        sorok = []
        if fel.rogzitett:
            sorok.append("Rögzítve: " + ", ".join(fel.rogzitett) + " – a pontokban nem változik, ezért a hatása nem "
                         "becsülhető; az optimum ezen az értéken van.")
        sav = (e.get("dontesi_sav") or {}).get("sorok")
        if sav:
            xs = [s[cel] for s in sav if s.get(cel)]
            v0 = next((v.nev for v in fel.muveletelem.valtozok if v.nev not in fel.rogzitett), None)
            if v0 and len(xs) == 3:
                lo, hi = min(x[v0] for x in xs), max(x[v0] for x in xs)
                if hi > lo * 1.002:                   # korláton ülő optimumnál a sáv egy pont – nem írjuk ki
                    sorok.append(f"95%-os sáv (a modell két burkolójával): {v0} {szamfmt(lo, 1 if lo >= 10 else 3)}–"
                                 f"{szamfmt(hi, 1 if hi >= 10 else 3)} – részletek lent.")
                else:
                    sorok.append(f"A modell bizonytalansága a javasolt {v0}-t nem mozdítja el (korlát határolja).")
        if fel.ovatos and "T_ovatos" in o and e.get("ovatos_valoszinuseg"):
            sorok.append(f"Óvatos optimum: az éltartam kb. {szamfmt(100 * e['ovatos_valoszinuseg'], 0)} % valószínűséggel "
                         f"legalább {szamfmt(o['T_ovatos'], 1)} min (a modell várható értéke {szamfmt(o['T'], 1)} min).")
        if fel.gazd.t_mell:                           # D7: a mellékidő a műveletelemre eső (Somló 1982, 47. o.)
            sorok.append(f"Mellékidővel együtt (műveletelemre): K_e + K_M·t_mell = {szamfmt(o['K'])} Ft · "
                         f"t_e + t_mell = {szamfmt(o['t_d'], 3)} min  \n:gray[Ha a darabon csak ez az egy műveletelem "
                         "készül, ez egyben a darabköltség és a darabidő.]")
        if sorok:
            st.caption("  \n".join(sorok))


def _abra(fel, e, me):
    """(ábra, fajta): a technológiai ablak, ha van két szabad döntési változó, különben az éltartam-modell."""
    try:
        fig = technologiai_ablak(fel, e, me) if len(fel.muveletelem.valtozok) - len(fel.rogzitett) >= 2 else None
    except Exception:
        fig = None
    if fig is not None:
        return fig, "ablak"
    try:
        return eltartam_abra(fel, e, me), "eltartam"
    except Exception:
        return None, None


def _halado(fd):
    b = fd.setdefault("beallitasok", {})
    with st.expander("Haladó beállítások"):
        c = st.columns(2)
        b["megoldo"] = c[0].selectbox("Megoldó", ["auto", "ga", "pso", "egzakt"],
                                      index=["auto", "ga", "pso", "egzakt"].index(b.get("megoldo", "auto")),
                                      format_func={"auto": "automatikus (GA + PSO, ha lehet egzakt)", "ga": "genetikus algoritmus",
                                                   "pso": "részecskeraj", "egzakt": "egzakt (csak hatványfüggvény)"}.get,
                                      key=kulcs("h_megoldo"))
        b["seed"] = int(c[1].number_input("Véletlenszám-mag (seed)", value=int(b.get("seed", 1)), step=1, key=kulcs("h_seed")))
        c = st.columns(2)
        b["ervenyesseg"] = c[0].selectbox("Érvényességi tartomány", ["burok", "doboz", "jelzes"],
                                          index=["burok", "doboz", "jelzes"].index(b.get("ervenyesseg", "burok")),
                                          format_func={"burok": "a mért pontok tartománya – konvex burok (korlát)",
                                                       "doboz": "változónkénti min–max (korlát)",
                                                       "jelzes": "csak jelzés (extrapolál)"}.get, key=kulcs("h_erv"))
        with c[1]:
            b["ovatos"] = st.toggle("Óvatos optimum", value=bool(b.get("ovatos")), key=kulcs("h_ov"),
                                    help="A modell várható éltartama helyett olyan éltartammal számol, amelyet a szerszám "
                                         "a választott valószínűséggel legalább elér.")
            if b["ovatos"]:
                # javaslat 7: valószínűség a z helyett (z = Φ⁻¹(p) a háttérben)
                from forgacs_opt.optimum import valoszinuseg_zbol, z_valoszinusegbol
                opc = [0.84, 0.90, 0.95, 0.99]
                p0 = b.get("ovatos_valoszinuseg") or valoszinuseg_zbol(float(b.get("z", 1.0)))
                p0 = min(opc, key=lambda p: abs(p - p0))
                p = st.selectbox("Biztonság: az éltartam legalább ekkora valószínűséggel", opc, index=opc.index(p0),
                                 format_func=lambda p: f"{100 * p:.0f} % (z = {z_valoszinusegbol(p):.2f})".replace(".", ","),
                                 key=kulcs("h_ovp"),
                                 help="Az ln T előrejelzési hibáját normális eloszlásúnak feltételezve (a Gauss-folyamatnál "
                                      "ez a modell része, a regressziónál közelítés): ekkora valószínűséggel lesz az "
                                      "éltartam legalább a számolt érték.")
                b["ovatos_valoszinuseg"], b["z"] = float(p), z_valoszinusegbol(p)
        el = fd["eltartam"]
        if el.get("mod") == "pontok" and (el.get("modellalkotas") or "alap") == "alap":
            opc =["auto", "loglin", "szakaszos", "colding", "gp", "rbf"]
            el["modell"] = st.selectbox("Modell (kézi felülbírálás)", opc, index=opc.index(el.get("modell") or "auto"),
                                        format_func={"auto": "automatikus (kihagyásos próba alapján)", "loglin": "Taylor-típusú",
                                                     "szakaszos": "szakaszos Taylor (töréspontokkal)",
                                                     "colding": "Colding", "gp": "Gauss-folyamat", "rbf": "RBF"}.get,
                                        key=kulcs("h_modell"))
            st.caption("A pontok súlya a 3. lépés ponttáblájában, a „Több oszlop” kapcsolóval állítható.")


def _szimbolikus_reszletek(me):
    """Szimbolikus módban: a választott képlet, a jelölt képletek (méret szerint) és az alapmód összevetése ugyanazokkal
    a kereszt-validációs hajtásokkal."""
    from forgacs_opt.abrak_d import szimbolikus_front_abra
    sz = me.szimbolikus
    ajanlott = sz.get("ajanlott", "szimbolikus")
    st.markdown(f"**Szimbolikus regresszió** – a talált képlet ({sz['meret']} elemű; a hibát {sz['hajtas']}-szörös "
                "kereszt-validáció méri, egyenlő hibánál a kisebb képlet nyer)"
                + (":" if ajanlott == "szimbolikus" else " – nem érdemben pontosabb a Taylor-típusú modellnél, ezért az "
                   "optimálás azzal számol:"))
    st.latex(sz["keplet"]["latex"])
    fig = szimbolikus_front_abra(me)
    if fig is not None:
        st.pyplot(fig, clear_figure=True, width="content")
    st.dataframe(pd.DataFrame([{"képlet": j["keplet"], "méret": j["meret"],
                                "kereszt-validált hiba ennél a méretnél, RMSE(ln T)": szamfmt(j["cv_rmse"], 3),
                                "hihető": "igen" if j["hiheto"] else f"nem – {j['ok']}",
                                "választott": _igen(j["valasztott"])} for j in sz["jeloltek"]]), hide_index=True)
    stab = sz.get("stabilitas")
    if stab:
        st.markdown(f"**Stabilitás** – a keresés {stab['futasok']} különböző véletlenszám-maggal: {stab['egyezo']} futás adott "
                    f"a választottal egyenértékű képletet (ln T-ben legfeljebb {szamfmt(stab['tures'], 3)} RMS eltérés), "
                    f"{stab['azonos_alak']} pontosan azonos alakút – "
                    + ("a képletalak stabil." if stab["stabil"] else ":red[a képletalak bizonytalan.]"))
        st.caption("  \n".join(f"{i}. futás: {k}" for i, k in enumerate(stab["kepletek"], 1)))
    st.markdown("**Összevetés az alapmód modelljeivel** – ugyanazokkal a hajtásokkal (a kihagyott pontok az illesztésben "
                "nem vettek részt):")
    t = me.osszefoglalo()
    t = pd.DataFrame({"modell": t["jelölt"], "paraméterszám": t["paraméter"],
                      "kereszt-validált hiba, RMSE(ln T)": [szamfmt(x, 3) for x in t["loo_rmse"]],
                      "átlagos eltérés, %": [szamfmt(x, 1) for x in t["loo_atlag_pct"]],
                      "medián eltérés, %": [szamfmt(x, 1) for x in t["loo_median_pct"]],
                      "választott": [_igen(x) for x in t["választott"]],
                      "megjegyzés": t["megjegyzés"].fillna("").astype(str).str.replace("összevetés (alapmód)", "alapmód")})
    st.dataframe(t, hide_index=True)


def _reszletek(fd, fel, me, e, uz, ablak_png=None):
    with st.expander("Részletek"):
        if ablak_png is not None:                     # K-terv 3. pont: a technológiai ablak teljes szélességben
            st.markdown("**Technológiai ablak** – a költség szintvonalai (többlet a költségoptimumhoz képest), a korlátok és "
                        "a nem megengedett tartomány a két döntési változó síkjában")
            st.image(ablak_png, width="stretch")
        fig = eltartam_abra(fel, e, me)
        if fig is not None:
            st.markdown("**Éltartam-modell** – a modell a költségoptimum többi változóértékénél, a mért pontokkal")
            st.pyplot(fig, clear_figure=True, width="content")
        if e.get("javasolt_probak"):
            st.markdown("**Javasolt következő próba** – ahol egy új üzemi pont vagy mérés a legtöbbet javítana "
                        "(a költségoptimum +10 %-os környezetében, ill. a szűk mért tartomány kiterjesztésére):")
            st.dataframe(pd.DataFrame([{**{_oszlop(v): _ertek(p[v.nev]) for v in fel.muveletelem.valtozok if v.nev in p},
                                        "várható T, min": szamfmt(p["T"], 1),
                                        "σ(ln T)": szamfmt(p["lnT_szoras"], 3) if p.get("lnT_szoras") is not None else "–",
                                        "költségtöbblet, %": _szazalek(p["K_m_tobblet_pct"]),
                                        "miért": p.get("indok", "")}
                                       for p in e["javasolt_probak"]]), hide_index=True)
        sav = e.get("dontesi_sav")
        if sav:
            st.markdown("**Döntési sáv** – az optimum az éltartam-modell két 95 %-os burkolójával is (alsó = óvatos: "
                        "rövidebb éltartammal számol; felső = optimista). A különbség a döntés kockázata.")
            sor = []
            for s in sav["sorok"]:
                for cel in ("K_m", "t_m"):
                    x = s.get(cel)
                    if x:
                        sor.append({"burkoló": s["burkolo"], "célfüggvény": "költség" if cel == "K_m" else "idő",
                                    **{_oszlop(v): _ertek(x[v.nev]) for v in fel.muveletelem.valtozok},
                                    "T, min": szamfmt(x["T"], 1),
                                    **{CEL_OSZLOP[c][0]: (szamfmt(x[c], CEL_OSZLOP[c][1]) if c == cel else "–")
                                       for c in ("K_m", "t_m")}})
            st.dataframe(pd.DataFrame(sor), hide_index=True)
        for cel, cim in (("K_m", "költség"), ("t_m", "idő")):
            lok = ((e["optimumok"].get(cel) or {}).get("lokalis_minimumok")
                   or (e["portfolio"][cel].get("lokalis_minimumok") or []))
            if len(lok) > 1:
                st.markdown(f"**Több helyi minimum ({cim})** – a cellás keresés szerint (a legjobb az ajánlott):  \n"
                            + "  \n".join("– " + ", ".join(f"{k} = {szamfmt(v, 3)}" for k, v in l.items()) for l in lok[:5]))
        figy = list(dict.fromkeys(list(uz) + e["figyelmeztetesek"]))
        if figy:
            st.markdown("**Megjegyzések és figyelmeztetések**  \n" + "  \n".join(f"– {f}" for f in figy))
        if me is not None and me.szimbolikus:
            _szimbolikus_reszletek(me)
        elif me is not None:
            st.markdown("**Modelljelöltek** (kihagyásos próba: egy-egy pont nélkül illesztett modell hibája)")
            t = me.osszefoglalo()
            t = pd.DataFrame({"modell": t["jelölt"], "paraméterszám": t["paraméter"],
                              "választható": [_igen(x) for x in t["választható"]],
                              "választott": [_igen(x) for x in t["választott"]],
                              "kihagyásos hiba, RMSE(ln T)": [szamfmt(x, 3) for x in t["loo_rmse"]],
                              "átlagos eltérés, %": [szamfmt(x, 1) for x in t["loo_atlag_pct"]],
                              "medián eltérés, %": [szamfmt(x, 1) for x in t["loo_median_pct"]],
                              "megjegyzés": t["megjegyzés"].fillna("").astype(str)})
            st.dataframe(t, hide_index=True)
        if me is not None:
            fig = loo_abra(me)
            if fig is not None:
                st.pyplot(fig, clear_figure=True, width="content")
                st.caption("Oszlop: a hiba, RMSE(ln T); hibasáv: a standard hiba; szürke pontok: a pontonkénti eltérés "
                           "|ln T mért − ln T becsült|. A választott modell vastag kerettel.")
            ki = _kiugro_pontok(me, fel)
            if ki is not None and len(ki):
                st.markdown(f"**Legnagyobb eltérésű pontok** – a választott modell {len(ki)} legnagyobb "
                            + ("kereszt-validált" if me.szimbolikus else "kihagyásos") + " eltérése (a becsült érték a "
                            "pont nélkül illesztett modellből). Ha egy pont mérési hibának tűnik, a 3. lépés ponttáblájában "
                            "a „Több oszlop” → „Használ” jelöléssel kizárható; a program automatikusan nem zár ki pontot.")
                st.dataframe(ki, hide_index=True)
        for cel, cim in (("K_m", "Költségoptimum"), ("t_m", "Időoptimum")):
            pf = e["portfolio"][cel]
            st.markdown(f"**{cim}** – {pf['indoklas']}" + (f" · {pf['egyezes']}" if pf["egyezes"] else ""))
            oszlop, tiz = CEL_OSZLOP[cel]                                           # D7, K-terv 5: „jel, mértékegység”
            sorok = []
            for mm, x in pf["megoldok"].items():
                x = x or {}
                sorok.append({"megoldó": MEGOLDO_NEV.get(mm, mm),
                              oszlop: szamfmt(x[cel], tiz) if x.get(cel) is not None else "–",
                              "kiértékelés": f"{int(x['kiertekelesek'])}" if x.get("kiertekelesek") is not None else "–",
                              "idő, s": szamfmt(x["ido"], 2) if x.get("ido") is not None else "–"})
            st.dataframe(pd.DataFrame(sorok), hide_index=True)
        if e.get("gazdasagi_erzekenyseg"):
            st.markdown("**Gazdasági érzékenység** (±30 %; veszteség: a mostani optimum többletköltsége a megváltozott "
                        "adatokkal)")
            sorok = []
            for s in e["gazdasagi_erzekenyseg"]:
                sor = {"tényező": str(s["tenyezo"]).replace("K_S", "K_sz"),
                       "változás": _szazalek(100 * (s["szorzo"] - 1), 0) + " %", "megoldás": _igen(s.get("megoldas"))}
                v0 = next((k[2:-4] for k in s if k.startswith("d_") and k.endswith("_pct")), None)
                vv = next((v for v in fel.muveletelem.valtozok if v.nev == v0), None)
                if s.get("megoldas") and v0:
                    sor[f"új optimum: {_oszlop(vv) if vv else v0}"] = _ertek(s[v0])
                    sor[f"{v0} változása, %"] = _szazalek(s[f"d_{v0}_pct"])
                    sor["K_e új optimum, Ft"] = szamfmt(s["K_m"], 2)
                    sor["veszteség, %"] = szamfmt(s["veszteseg_pct"], 2)
                sorok.append(sor)
            st.dataframe(pd.DataFrame(sorok).fillna("–"), hide_index=True)
        if "referencia" in e:
            r = e["referencia"]
            st.caption(f"Jelenlegi beállítás (műveletelemre): K_e = {szamfmt(r['K_m'])} Ft, t_e = {szamfmt(r['t_m'], 3)} min, "
                       f"T = {szamfmt(r['T'], 1)} min" + ("" if r["megengedett"] else " – nem teljesíti az összes korlátot"))
        oldalak = sorted({p.get("eredeti") for p in fd["eltartam"].get("pontok") or []
                          if katalogusbol(p.get("forras")) and p.get("eredeti")})          # D5: régi kód és új címke
        if oldalak:
            st.markdown("**Felhasznált gyártói oldalak:** " + "; ".join(oldalak[:12]))


def megjelenit(fd):
    fej, letolt_hely, gomb = st.columns([3.1, 0.9, 1], vertical_alignment="bottom")
    letolt_hely = letolt_hely.empty()                 # eredmény után: „Letöltés” lenyíló gomb (a fejlécben nem foglal sort)
    with fej:
        hely = fejlec("eredmeny")
    kesz = hianylista(hely, fd, "eredmeny")
    if gomb.button("Optimalizálás", type="primary", disabled=not kesz, width="stretch", key="optimalizalas"):
        szamol(fd)
    if not kesz:
        st.caption("Az előző lépések hiányzó adatainak pótlása után számolható (lásd az oldalsávot).")
    if st.session_state.get("eredm_hiba"):
        hiba_doboz(st.session_state["eredm_hiba"], "eredmeny", "A feladat nem számolható.")
    r = st.session_state.get("eredm")
    if not r:
        if kesz and not st.session_state.get("eredm_hiba"):       # ne legyen üres az oldal (pl. példa betöltése után)
            st.info("Minden adat megvan. Az „Optimalizálás” gomb kiszámolja a legolcsóbb és a leggyorsabb beállítást "
                    "(néhány másodperc).", icon=":material/play_circle:")
        _halado(fd)
        return
    fel, me, e, uz = r["fel"], r["me"], r["e"], r["uz"]
    if r["kulcs"] != _kulcs(fd):
        st.info("A feladat azóta megváltozott – az „Optimalizálás” gombbal számold újra.")
    cols = st.columns(2)
    for col, (cel, cim, alcim) in zip(cols, KARTYA):
        _kartya(col, fel, e, cel, cim, alcim)
    if any(e["optimumok"][c] is None for c, _, _ in KARTYA):
        if "diag" not in r:
            r["diag"] = nincs_megoldas(fel)
        hiba_doboz(r["diag"], "eredmeny", "Nincs megengedett megoldás.")
    g = fel.muveletelem.geometria(fel.geometria)
    if fel.geometria.get("sablon") == "hosszesztergalas" and all(k in g for k in ("D", "L", "ap")):
        kesz = g["D"] - 2 * g["ap"]
        if kesz > 0 and g["L"] / kesz > 3:
            st.caption(f"⚠ Karcsú munkadarab (L/D = {szamfmt(g['L'] / kesz, 1)} > 3): rezgés és lehajlás veszélye – a "
                       "program ezt nem modellezi; szükség esetén szegnyereg vagy bábtámasz.")
    fig, fajta = _abra(fel, e, me)
    png = None
    if fig is not None:
        png = abra_png(fig)                           # K-terv 3. pont: 300 dpi (a letöltés és a nagy nézet is ez)
        import matplotlib.pyplot as plt
        plt.close(fig)
    # K-terv kiegészítés (2026-11-29, a felhasználó kérése): az ábra csak a Részletekben van (teljes szélességben), az
    # eredményoldalon nem – a kicsinyített kép olvashatatlan volt
    o = e["optimumok"]["K_m"] or e["optimumok"]["t_m"]
    if o:
        st.markdown("**Miért ez az eredmény?**  \n" + " ".join(miert(fel, o)))
    # a tartomány-jelzéseket a „Miért?” már elmondja; itt csak a többi (legfeljebb 2), a teljes lista a Részletekben
    for f in [f for f in e["figyelmeztetesek"] if "-optimum: " not in f][:2]:
        st.caption("⚠ " + f)
    _halado(fd)
    # letöltések a fejlécben, lenyíló gomb mögött (2026-11-10: a keskeny oszlopban a három gomb felirata levágódott,
    # és a sor miatt a „Részletek” a képernyő alá csúszott)
    with letolt_hely.container():
        with st.popover("Letöltés", width="stretch", icon=":material/download:"):
            st.download_button("Eredmény (JSON)", json_ba(e).encode("utf-8"), "eredmeny.json", "application/json",
                               width="stretch", help="Az optimumok, a modell és a figyelmeztetések.", key="le_eredmeny")
            st.download_button("Feladat (JSON)", feladat_json(fd).encode("utf-8"), "feladat.json", "application/json",
                               width="stretch", help="A bemenő adatok – később visszatölthető.", key="le_feladat")
            if png:
                st.download_button("Ábra (PNG)", png, "abra.png", "image/png", width="stretch",
                                   help="Az eredményoldal ábrája képként (300 dpi).", key="le_abra")
    _reszletek(fd, fel, me, e, uz, png if fajta == "ablak" else None)