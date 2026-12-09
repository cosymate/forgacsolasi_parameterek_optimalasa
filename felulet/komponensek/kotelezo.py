"""Kötelezőség és érvényesség EGY helyen (E-terv E.2, E.8): ezt használja a lépés fejléce, a „Tovább” gomb, az oldalsáv
haladásjelzője és a teszt. Streamlit nélkül."""
from __future__ import annotations

from typing import Dict, List, Tuple

from forgacs_opt.kepletatalakito import feldolgoz
from forgacs_opt.muveletelem import muveletelem

from ..allapot import get, kepletes, keplet_valtozok, kitoltott_sorok, korlat_ismeretlen_nevek, seged_csoportok, ures
from ..definiciok import ALLANDO_CIMKE, LEPES_KODOK


def _muvelet(fd):
    """1. lépés – a feladat leírása: döntési változók, a feladat állandói, képletek, főidő."""
    if fd.get("muveletelem") is None:
        return [("A feladat leírása", "muveletelem")]
    h = []
    g = fd.get("geometria") or {}
    for i, v in enumerate(g.get("valtozok") or [], 1):
        if ures(v.get("nev")):
            h.append((f"{i}. változó neve", f"geometria.valtozok.{i}.nev"))
        if ures(v.get("min")) or ures(v.get("max")):
            h.append((f"„{v['nev']}” tartománya" if v.get("nev") else f"{i}. változó tartománya",
                      f"geometria.valtozok.{i}.min"))
    if not g.get("valtozok"):
        h.append(("Legalább egy döntési változó", "geometria.valtozok"))
    csop = seged_csoportok(fd)
    for i, s in enumerate(kitoltott_sorok(g.get("segedmennyisegek")), 1):
        if ures(s.get("nev")):
            h.append((f"{i}. segédmennyiség neve", f"geometria.segedmennyisegek.{i}.nev"))
        elif kepletes(s):
            if ures(s.get("keplet")) and s.get("nev") != "he":
                h.append((f"„{s['nev']}” képlete", f"geometria.segedmennyisegek.{i}.keplet"))
        elif ures(s.get("ertek")) and s["nev"] in csop["feladat"]:
            h.append((f"„{s.get('cimke') or s['nev']}” ({s['nev']}) értéke", f"geometria.segedmennyisegek.{i}.ertek"))
    if ures(g.get("foido_keplet")):
        h.append(("Főidő-képlet", "geometria.foido_keplet"))
    return h


def _munkadarab(fd):
    """2. lépés – korlátok: minden korlátsornál képlet és legalább egy határ; a korlátok állandói; éltartam-tartomány."""
    h = []
    if fd.get("muveletelem") is None:
        return h
    g = fd.get("geometria") or {}
    for i, s in enumerate(kitoltott_sorok(g.get("korlat_kepletek")), 1):
        nev = s.get("nev") or f"{i}. korlát"
        if ures(s.get("keplet")):
            h.append((f"„{nev}” képlete", f"geometria.korlat_kepletek.{i}"))
        if ures(s.get("max")) and ures(s.get("min")):
            h.append((f"„{nev}” határa", f"geometria.korlat_kepletek.{i}"))
    csop = seged_csoportok(fd)
    vago = "Vágóerő-adat (kc1.1 és mc)"

    def felirat(n):                            # ugyanaz a név, mint a mező felirata (ismeretlen névnél a képletbeli név)
        if n in ("kc11", "mc"):
            return vago
        return f"{ALLANDO_CIMKE[n][0]} ({n})" if n in ALLANDO_CIMKE and n not in ALLANDO_CIMKE[n][0] else \
            (ALLANDO_CIMKE[n][0] if n in ALLANDO_CIMKE else f"„{n}” értéke")
    for s in g.get("segedmennyisegek") or []:
        if s.get("nev") in csop["korlat"] and ures(s.get("ertek")):
            h.append((felirat(s["nev"]), f"geometria.segedmennyisegek.{s['nev']}"))
    for n in korlat_ismeretlen_nevek(fd):      # a képletben szereplő, még meg nem adott név
        h.append((felirat(n), f"geometria.segedmennyisegek.{n}"))
    return list(dict.fromkeys(h))

def _eltartam(fd):
    el = fd.get("eltartam") or {}
    mod = el.get("mod")
    kod = fd.get("muveletelem")
    if not any(v.get("nev") for v in get(fd, "geometria.valtozok", []) or []):
        return [("Döntési változók (1. lépés)", "geometria.valtozok")]
    if mod is None:
        return [("Az éltartam megadásának módja", "eltartam.mod")]
    if mod == "pontok":
        jo = [p for p in el.get("pontok", []) if not ures(p.get("T"))]
        if len(jo) >= 2:
            return []
        nh = len(get(fd, "felulet.pt_hibak", []) or [])
        return [(f"Legalább 2 érvényes pont (most: {len(jo)}" + (f"; hibás vagy hiányos sor: {nh}" if nh else "") + ")",
                 "eltartam.pontok")]
    h = []
    if mod == "keplet":
        valt = keplet_valtozok(fd)
        r = feldolgoz(el.get("keplet_eredeti"), valt, get(fd, "felulet.keplet_nevek", {}),
                      get(fd, "felulet.keplet_szamok", {}))
        if r["ures"]:
            h.append(("Éltartam-képlet", "eltartam.keplet_eredeti"))
        h += [(f"A képlet „{s}” szimbólumának értéke vagy változója", f"felulet.keplet_szamok.{s}") for s in r["hianyzo"]]
    return h


def _koltseg(fd):
    """4. lépés: a gépóradíj, az élköltség és a csereidő kötelező; a mellékidő és a jelenlegi beállítás opcionális
    (kapcsoló nélkül, 2026-10-28 – a részben kitöltött jelenlegi beállítást a `hibak` jelzi)."""
    return [(c, f"gazdasagi.{k}") for k, c in (("K_M", "Gépóradíj K_M"), ("K_S", "Élköltség K_sz"),
                                               ("t_cs", "Szerszámcsere-idő t_cs")) if ures(get(fd, f"gazdasagi.{k}"))]


_FV = {"muvelet": _muvelet, "munkadarab": _munkadarab, "eltartam": _eltartam, "koltseg": _koltseg}


def hianyzo(fd: Dict, lepes: str) -> List[Tuple[str, str]]:
    """A lépés hiányzó kötelező adatai: [(címke, mező-útvonal)]. Az „eredmeny” lépés az összes előző lépés hiánya."""
    if lepes == "eredmeny":
        return [x for l in LEPES_KODOK[:-1] for x in hianyzo(fd, l)]
    if lepes != "muvelet" and fd.get("muveletelem") is None:
        return _muvelet(fd)
    return _FV.get(lepes, lambda fd: [])(fd)


# ---------------------------------------------------------------------- érvényesség
def _par(fd, a, b, nev, h):
    x, y = get(fd, a), get(fd, b)
    if not ures(x) and not ures(y) and x > y:
        h.append(f"{nev}: a legkisebb érték nagyobb a legnagyobbnál.")


def hibak(fd: Dict, lepes: str) -> List[str]:
    """Érvénytelen (nem hiányzó) értékek a lépésben – piros üzenetként, a „Tovább” ilyenkor is tiltott."""
    if lepes == "eredmeny":
        return [x for l in LEPES_KODOK[:-1] for x in hibak(fd, l)]
    h: List[str] = []
    kod = fd.get("muveletelem")
    if lepes == "muvelet" and kod is not None:
        g = fd.get("geometria") or {}
        for v in g.get("valtozok") or []:
            lo, hi = v.get("min"), v.get("max")
            if not ures(lo) and not ures(hi) and not 0 < lo < hi:
                h.append(f"A(z) „{v.get('nev')}” tartománya érvénytelen (0 < min < max kell).")
        ert = {s.get("nev"): s.get("ertek") for s in g.get("segedmennyisegek") or []}
        if g.get("sablon") == "homlokmaras" and not ures(ert.get("ae")) and not ures(ert.get("D_c")) and ert["ae"] > ert["D_c"]:
            h.append("A fogásszélesség (ae) nem lehet nagyobb a maróátmérőnél (D_c).")
        h += _kepletek_ellenorzese(fd, lepes)
    if lepes == "munkadarab" and kod is not None:
        for s in (fd.get("geometria") or {}).get("korlat_kepletek") or []:
            if not ures(s.get("min")) and not ures(s.get("max")) and s["min"] > s["max"]:
                h.append(f"„{s.get('nev') or s.get('keplet')}”: a legkisebb érték nagyobb a legnagyobbnál.")
        eta = next((s.get("ertek") for s in (fd.get("geometria") or {}).get("segedmennyisegek") or []
                    if s.get("nev") == "eta"), None)
        if not ures(eta) and not 0 < eta <= 1:
            h.append("A hatásfok (eta) 0 és 1 közé essen.")
        _par(fd, "korlatok.T_min", "korlatok.T_max", "Éltartam-tartomány", h)
        from ..allapot import korlat_T_ben
        for nev in korlat_T_ben(fd):
            h.append(f"„{nev}”: a korlátképletben nem szerepelhet az éltartam (T) – az éltartamra a lap alján lévő "
                     "éltartam-tartomány (legkisebb / legnagyobb éltartam) való.")
        h += _kepletek_ellenorzese(fd, lepes)
    if lepes == "eltartam" and kod is not None:
        el = fd.get("eltartam") or {}
        nh = len(get(fd, "felulet.pt_hibak", []) or []) if el.get("mod") == "pontok" else 0
        if nh:
            h.append(f"A ponttáblában {nh} sor hibás vagy hiányos (lásd a tábla alatt) – javítsd vagy töröld a sort.")
        if get(fd, "felulet.modell_hiba"):
            h.append("Ebből az éltartam-megadásból még nem építhető modell – az okot és a teendőt lásd a lépés alján.")
        for v, d in (el.get("doboz") or {}).items():
            if d and len(d) == 2 and not ures(d[0]) and not ures(d[1]) and d[0] > d[1]:
                h.append(f"Érvényességi tartomány ({v}): a legkisebb érték nagyobb a legnagyobbnál.")
        if el.get("mod") == "keplet":
            valt = keplet_valtozok(fd)
            r = feldolgoz(el.get("keplet_eredeti"), valt, get(fd, "felulet.keplet_nevek", {}),
                          get(fd, "felulet.keplet_szamok", {}))
            if r["hiba"]:
                h.append(r["hiba"])
    if lepes == "koltseg" and kod is not None:
        ref = fd.get("referencia") or {}
        nevek = [v.get("nev") for v in get(fd, "geometria.valtozok", []) or [] if v.get("nev")]
        megadott = [n for n in nevek if not ures(ref.get(n))]
        if megadott and len(megadott) < len(nevek):
            hiany = ", ".join(n for n in nevek if n not in megadott)
            h.append(f"A jelenlegi beállításnál minden változót adj meg (hiányzik: {hiany}) – vagy hagyd üresen az egészet.")
        if any(ref.get(n) is not None and ref[n] <= 0 for n in megadott):
            h.append("A jelenlegi beállítás értékei pozitívak legyenek.")
        km = get(fd, "gazdasagi.K_M")
        if not ures(km) and km <= 0:
            h.append("A gépóradíj (K_M) pozitív kell legyen.")
        for k, nev in (("K_S", "élköltség (K_sz)"), ("t_cs", "szerszámcsere-idő (t_cs)"), ("t_mell", "mellékidő (t_mell)")):
            x = get(fd, f"gazdasagi.{k}")
            if not ures(x) and x < 0:
                h.append(f"A(z) {nev} nem lehet negatív.")
    return h


def _kepletek_ellenorzese(fd, lepes) -> List[str]:
    """A képletek tartalmi ellenőrzése a magon át (ismeretlen név, hibás szerkezet, foglalt név) – csak ha a lépés már
    hiánytalan (különben a hiánylista szól)."""
    if hianyzo(fd, lepes) or (lepes != "muvelet" and hianyzo(fd, "muvelet")):
        return []                       # a hiányos 1. lépés (pl. névtelen változó) ott jelez, nem a korlátoknál
    from ..allapot import tisztit
    try:
        g = tisztit(fd)["geometria"]
        if lepes == "muvelet":
            g = {**g, "korlat_kepletek": []}
        muveletelem("egyeni", g).geometria(g)
    except ValueError as hiba:
        return [str(hiba)]
    return []


def lepes_kesz(fd: Dict, lepes: str) -> bool:
    return not hianyzo(fd, lepes) and not hibak(fd, lepes)
