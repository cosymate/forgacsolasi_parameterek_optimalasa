"""Élő összefoglaló a 3. lépés alján (E.4, E.9): legfeljebb 3 mondat arról, milyen modellt épített a program, mennyire
pontos, és mely változók hatása nem becsülhető – plusz egy kis ábra (pontok és a modell görbéje vc szerint).
A modellépítés gyorsítótárazott (a feladat éltartam-része a kulcs)."""
from __future__ import annotations

import json
import re
from typing import Dict, List

import numpy as np
import streamlit as st

from ..allapot import tisztit
from ..definiciok import VALTOZO_NEV
from .mezok import szamfmt

NEV = {"loglin": "Taylor-típusú", "szakaszos": "szakaszos Taylor-típusú", "colding": "Colding-típusú",
       "gp": "rugalmas (Gauss-folyamat)", "rbf": "RBF-interpolációs"}


def _szimbolikus_mondatok(me) -> List[str]:
    n = len(me.tabla)
    j = next(j for j in me.jeloltek if j.kod == "szimbolikus")
    s = j.stat()
    ki = [f"{n} pontból szimbolikus regresszióval képletet alkottam ({me.szimbolikus['meret']} elemű kifejezés)."]
    if np.isfinite(s["loo_median_pct"]):
        ki.append(f"Előrejelzési hiba {me.szimbolikus['hajtas']}-szörös kereszt-validációval (a kihagyott pontok sem a "
                  f"képlet keresésében, sem az illesztésében nem vettek részt): átlagosan "
                  f"{szamfmt(s['loo_atlag_pct'], 1)} %, medián {szamfmt(s['loo_median_pct'], 1)} %.")
    ll = next((x for x in me.jeloltek if x.kod == "loglin"), None)
    if me.valasztott == "loglin" and ll is not None:
        ki.append(f"Ugyanígy mérve a Taylor-típusú (log-lineáris) modell átlagosan {szamfmt(ll.stat()['loo_atlag_pct'], 1)} % – "
                  "a képlet nem érdemben pontosabb, ezért a Taylor-típusú modellel számolok.")
        return ki[:3]
    from forgacs_opt.modellalkotas.valasztas import alap_legjobb
    lj = alap_legjobb(me.jeloltek)
    if lj is not None:
        ki.append(f"Ugyanígy mérve az alapmód legjobb modellje ({lj.nev}): átlagosan "
                  f"{szamfmt(lj.stat()['loo_atlag_pct'], 1)} %.")
    return ki[:3]


def mondatok(me, muveletelem) -> List[str]:
    """A modellalkotás eredménye legfeljebb 3 mondatban (Streamlit nélkül is hívható)."""
    if me.szimbolikus:
        return _szimbolikus_mondatok(me)
    n = len(me.tabla)
    par = ""
    if me.valasztott == "loglin" and "vc" in getattr(me.modell, "b", {}):
        par = f" (m = {-1.0 / me.modell.b['vc']:.3g})".replace(".", ",")
    ki = [f"{n} pontból {NEV.get(me.valasztott, me.valasztott)} modellt építettem{par}."]
    j = next(j for j in me.jeloltek if j.kod == me.valasztott)
    st_ = j.stat()
    if np.isfinite(st_["loo_median_pct"]):
        hiba, atlag = st_["loo_median_pct"], st_["loo_atlag_pct"]
        f = lambda x: szamfmt(x, 1) if x < 1000 else "> 1000"
        ki.append(f"Előrejelzési hiba (egy-egy pontot kihagyva): átlagosan {f(atlag)} %, medián {f(hiba)} %"
                  + (" – a modell nagyon bizonytalan, adj meg több pontot." if hiba > 50 else "."))
    nem = []
    for k, v in me.allando.items():
        nev, egys = VALTOZO_NEV.get(k, (k, ""))
        nem.append(f"a(z) {nev} hatása nem becsülhető – minden pont {szamfmt(v, 3).rstrip('0').rstrip(',')} {egys}")
    if nem:
        ki.append((("; ".join(nem)) + ", ezért az optimum is ezen az értéken lesz.").capitalize())
    else:
        gp = next((j for j in me.jeloltek if j.kod == "gp"), None)
        m = re.search(r"legalább (\d+)", gp.ok) if gp is not None and not gp.valaszthato else None
        if m:
            ki.append(f"Rugalmasabb modellhez (Gauss-folyamat) legalább {m.group(1)} pont kellene.")
    return ki[:3]


@st.cache_data(show_spinner="Modellalkotás a pontokból…", max_entries=50)
def _elonezet(allapot: str) -> Dict:
    from forgacs_opt.feladatleiro import betolt
    d = json.loads(allapot)
    from .hibakezeles import ertelmez
    try:
        fel, me, _, _, uz = betolt(d)
    except Exception as hiba:
        info = ertelmez(hiba)
        return {"hiba": info}
    ki = {"hiba": None, "leiras": fel.eltartam.leiras, "uzenetek": [u for u in uz if "hatására nincs adat" not in u
                                                                   and "a pontokban állandó" not in u]}
    if me is not None:
        try:
            ki["mondatok"] = mondatok(me, fel.muveletelem)
        except Exception:                                       # a mondatok csak tájékoztatnak – hiba esetén a leírás marad
            ki["mondatok"] = [f"{len(me.tabla)} pontból modellt építettem: {fel.eltartam.leiras}."]
        ki["valasztott"] = me.valasztott
        tabla = me.osszefoglalo()
        ki["jeloltek"] = tabla.to_json(orient="records", force_ascii=False)
        if me.szimbolikus:
            ki["szimbolikus"] = {**me.szimbolikus, "doboz": {k: list(v) for k, v in me.modell.doboz.items()}}
            fontos = ("képletalak bizonytalan", "alapmód", "nem szerepel", "Taylor-alaknál")   # előre (legfeljebb 2 látszik)
            ki["uzenetek"].sort(key=lambda u: not any(f in u for f in fontos))
    mod = fel.eltartam
    try:
        from forgacs_opt.abrak_d import pontok_atszamitva
        from forgacs_opt.optimum import fo_nev
        fo = fo_nev(fel)                                        # D4: a fő (sebesség jellegű) változó, alapból vc
        egysegek = {v.nev: v.egyseg for v in fel.muveletelem.valtozok}
        g = fel.muveletelem.geometria(fel.geometria)
        lo, hi = mod.doboz.get(fo, (None, None))
        if lo is None:
            return ki
        xs = np.geomspace(lo, hi, 60)
        x = {}
        for v in fel.muveletelem.valtozok:
            if v.nev == fo:
                x[fo] = xs
            elif me is not None and v.nev in me.tabla:
                x[v.nev] = float(np.exp(np.median(np.log(me.tabla[v.nev]))))
            elif v.nev in fel.rogzitett:
                x[v.nev] = fel.rogzitett[v.nev]
            elif v.nev in mod.doboz:
                x[v.nev] = float(np.sqrt(mod.doboz[v.nev][0] * mod.doboz[v.nev][1]))
        vb = fel.muveletelem.eltartam_bemenet(x, g, fel.szerszam)
        T = np.asarray(mod.T(vb), float) * np.ones_like(xs)
        jo = np.isfinite(T) & (T > 0) & (T < 1e6)               # határozatlan modellnél T → ∞: az ábra csak a véges részt
        rog = {k: v for k, v in x.items() if k != fo}
        if jo.sum() >= 2:
            from forgacs_opt.abrak_d import _seged_eltartam
            seged = _seged_eltartam(fel)                        # az éltartamban is szereplő segédmennyiségek (pl. ap)
            felirat = {**rog, **{k: v for k, (v, _) in seged.items()}}
            ki["gorbe"] = {"fo": fo, "egyseg": egysegek.get(fo, ""), "x": xs[jo].tolist(), "T": T[jo].tolist(),
                           "rogzitett": felirat, "egysegek": {**{k: egysegek.get(k, "") for k in rog},
                                                              **{k: u for k, (_, u) in seged.items()}}}
        if me is not None and fo in me.tabla:
            # K-terv 1. pont: a pontok a szelet (a görbe) beállítására átszámítva, ahogy a Részletek ábráján
            t = me.tabla
            at = pontok_atszamitva(fel, t, rog, fo, g)
            ki["pontok"] = {"fo": fo, "egyseg": egysegek.get(fo, ""), "x": t[fo].tolist(), "T": t["T"].tolist(),
                            "T_at": None if at is None else at.tolist()}
    except Exception:
        pass
    return ki


def elonezet(fd) -> Dict:
    d = tisztit(fd)
    d["gazdasagi"] = {"K_M": 1.0, "K_S": 1.0, "t_cs": 1.0}
    d.pop("felulet", None)
    return _elonezet(json.dumps(d, sort_keys=True, default=str))


def abra(e: Dict):
    """K-terv 1. pont: a modell szelete a pontokkal – a pontok a szelet beállítására átszámítva (ahogy a Részletek
    éltartam-ábráján), a nyers pontok halványan; stílus: ABRASTILUS 10. pont."""
    from forgacs_opt.abrak_d import elonezet_abra
    return elonezet_abra(e)


def megjelenit(fd):
    """A 3. lépés élő összefoglalója: ≤ 3 mondat + legfeljebb 2 figyelmeztetés + ábra lenyílóban. Soha nem dob kivételt:
    ismert ok → célzott üzenet (és ugrógomb, ha a hiba egy másik lépés adatából ered); ismeretlen → rövid üzenet + részletek."""
    from .hibakezeles import ertelmez, hiba_doboz, vezerlo_kivetel
    try:
        e = elonezet(fd)
        if e.get("hiba"):
            hiba_doboz(e["hiba"], "eltartam", "Ebből még nem építhető modell.")
            return e
        if e.get("mondatok"):
            st.success(" ".join(e["mondatok"]))
        else:
            st.success(f"Megadott összefüggés: {e.get('leiras', '–')}.")
        for u in e.get("uzenetek", [])[:2]:
            st.caption("ⓘ " + u)
        try:
            fig = abra(e)
        except Exception:                          # az ábra csak szemléltet – rajzolási hiba ne takarja el az összefoglalót
            fig = None
        if fig is not None:
            with st.expander("Ábra: pontok és a modell"):
                st.pyplot(fig, clear_figure=True, width="content")
        return e
    except Exception as hiba:
        if vezerlo_kivetel(hiba):
            raise
        hiba_doboz(ertelmez(hiba), "eltartam", "Az összefoglaló nem készíthető el.")
        return {}