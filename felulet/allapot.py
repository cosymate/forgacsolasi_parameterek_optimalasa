"""A felület állapota (Streamlit nélkül): a feladat a feladatleíró séma (forgacs_opt/feladatleiro.py) szerinti szótár,
kiegészítve a „felulet” kulccsal (korlát-kapcsolók, választott éltartam-mód, képletszerkesztő-hozzárendelések) – a
`betolt` ezt figyelmen kívül hagyja. A felület az üres mezőket None-nal tárolja; a számításhoz a `tisztit` állítja elő
a betölthető feladatot (üres értékek és kikapcsolt korlátok nélkül)."""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from forgacs_opt.eltartam.pontok import alap_suly, forras_cimke, forras_felirat

from .definiciok import korlatok, sajat_mezok

BEALLITAS_ALAP = {"seed": 1, "megoldo": "auto", "ervenyesseg": "burok", "ovatos": False, "z": 1.0}


def ures_feladat() -> Dict:
    """Új feladat: az általános séma üresen (konzultáció 2026-10-27; felületi átdolgozás 2026-10-28 – nincs sablon,
    a felhasználó saját képleteiből és pontjaiból indul)."""
    return {"verzio": 1, "nev": "", "muveletelem": "egyeni",
            "geometria": {"valtozok": [{"nev": None, "egyseg": None, "min": None, "max": None}], "segedmennyisegek": [],
                          "foido_keplet": None, "foido_eredeti": None, "korlat_kepletek": []},
            "gep": {}, "szerszam": {}, "korlatok": {},
            "gazdasagi": {"K_M": None, "K_S": None, "t_cs": None, "t_mell": None},
            "eltartam": {"mod": None, "pontok": [], "modell": "auto"}, "referencia": {},
            "beallitasok": dict(BEALLITAS_ALAP), "felulet": {"korlatok": {}}}


def _csalad_keplet(el: Dict) -> Optional[str]:
    """A régi „Ismerem az összefüggést” (család) mód → saját képlet (a felület már csak pontokat és képletet ismer)."""
    p, cs = el.get("parameterek") or {}, el.get("csalad")
    g = lambda k: f"{float(p[k]):.10g}"
    if cs == "kiterjesztett_taylor":
        elo = "fz" if "fz" in (el.get("doboz") or {}) else "f"
        nevezo = "vc" + (f"*{elo}**{g('yv')}" if p.get("yv") else "") + (f"*ap**{g('xv')}" if p.get("xv") else "")
        return f"T = ({g('Cv')}/({nevezo}))**(1/{g('m')})"
    if cs == "egyszeru_taylor":
        return f"T = ({g('C_T')}/vc)**(1/{g('m')})"
    if cs == "colding":
        return (f"T = exp(({g('K')} - (log(he) - ({g('H')}))**2/(4*{g('M')}) - log(vc))/({g('N0')} - ({g('L')})*log(he)))")
    return None


# ---------------------------------------------------------------------- útvonalak
def get(fd: Dict, ut: str, alap: Any = None) -> Any:
    x = fd
    for r in ut.split("."):
        if not isinstance(x, dict) or x.get(r) is None:
            return alap
        x = x[r]
    return x


def set_(fd: Dict, ut: str, ertek: Any):
    r = ut.split(".")
    x = fd
    for k in r[:-1]:
        if not isinstance(x.get(k), dict):
            x[k] = {}
        x = x[k]
    x[r[-1]] = ertek


def ures(x) -> bool:
    return x is None or (isinstance(x, float) and not np.isfinite(x)) or (isinstance(x, str) and not x.strip())


def ures_sor(s: Dict) -> bool:
    """Teljesen kitöltetlen opcionális listasor (segédmennyiség, korlátképlet) – figyelmen kívül marad (F2)."""
    return all(ures(v) or v is False for k, v in (s or {}).items() if k != "kepletes")


def kitoltott_sorok(lista) -> List[Dict]:
    return [s for s in lista or [] if not ures_sor(s)]


# ---------------------------------------------------------------------- korlát-kapcsolók
def _van(fd, ut):
    return not ures(get(fd, ut))


def korlat_be(fd: Dict, k) -> bool:
    """A korlát be van-e kapcsolva: a felület tárolt kapcsolója, ennek hiányában a mezők kitöltöttsége (betöltött fájl)."""
    tarolt = get(fd, "felulet.korlatok", {}).get(k.kod)
    if tarolt is not None:
        return bool(tarolt)
    if k.kienzle:
        return _van(fd, "szerszam.kc11") and _van(fd, "szerszam.mc")
    return any(_van(fd, m.ut) for m in k.mezok if m.ut != "szerszam.r_eps")


# ---------------------------------------------------------------------- betöltés
def betoltheto(d: Dict) -> Dict:
    """Betöltött feladatleíró (példa, JSON) → a felület állapota; a régi egyéni alak általánossá alakul."""
    from forgacs_opt.sablonok import altalanosra
    fd = ures_feladat()
    from forgacs_opt.feladatleiro import gazdasagi_kulcsok
    d = altalanosra(gazdasagi_kulcsok(copy.deepcopy(d)))   # R-terv: általános alakra; a „K_sz” kulcs is elfogadva (Y5)
    for kk in ("verzio", "nev", "leiras", "muveletelem", "referencia", "anyag"):
        if kk in d:
            fd[kk] = d[kk]
    for kk in ("geometria", "gep", "szerszam", "korlatok"):
        fd[kk] = dict(d.get(kk) or {})
    fd["gazdasagi"].update(d.get("gazdasagi") or {})
    fd["eltartam"].update(d.get("eltartam") or {})
    fd["beallitasok"].update(d.get("beallitasok") or {})
    fd["felulet"].update(d.get("felulet") or {})
    if fd["muveletelem"] == "egyeni" and not fd["geometria"].get("valtozok"):
        g = fd["geometria"]
        fd["geometria"] = {
            "valtozok": [{"nev": "vc", "egyseg": "m/min", "min": g.get("vc_min"), "max": g.get("vc_max")},
                         {"nev": "f", "egyseg": "mm/ford", "min": g.get("f_min"), "max": g.get("f_max")}],
            "segedmennyisegek": [{"nev": p, "egyseg": "–", "ertek": g[p], "eltartam": False}
                                 for p in ("p1", "p2", "p3", "d_n") if g.get(p) is not None],
            "foido_keplet": g.get("foido_keplet"), "foido_eredeti": g.get("foido_keplet"), "korlat_kepletek": []}
    for v in fd["geometria"].get("valtozok") or []:          # a régi gépadatokból számolt határ kifelé, 4 értékes jegyre
        for kk, fv in (("min", np.floor), ("max", np.ceil)):
            x = v.get(kk)
            if isinstance(x, (int, float)) and x > 0:
                e = 10 ** (np.floor(np.log10(x)) - 3)
                v[kk] = float(fv(round(x / e, 6)) * e)
    for s in fd["geometria"].get("korlat_kepletek") or []:
        s.setdefault("eredeti", s.get("keplet"))
    for s in fd["geometria"].get("segedmennyisegek") or []:
        if s.get("keplet"):
            s.setdefault("eredeti", s["keplet"])
    fd["geometria"].setdefault("foido_eredeti", fd["geometria"].get("foido_keplet"))
    fk = fd["felulet"].setdefault("korlatok", {})
    for k in korlatok(fd["muveletelem"]):
        fk.setdefault(k.kod, korlat_be(fd, k))
    fu = fd["felulet"]
    if fu.pop("mellekido", True) is False:       # régi mentés: kikapcsolt mellékidő / referencia → üres mező
        fd["gazdasagi"]["t_mell"] = None
    if fu.pop("referencia", True) is False or not isinstance(fd.get("referencia"), dict):
        fd["referencia"] = {}
    el = fd["eltartam"]
    if el.get("mod") == "csalad":                 # a család mód már nincs a felületen → saját képlet
        kep = _csalad_keplet(el)
        el.update(mod="keplet", keplet=kep, keplet_eredeti=kep)
        for kk in ("csalad", "parameterek"):
            el.pop(kk, None)
    if el.get("mod") == "pontok" and any(ures(p.get("T")) and not ures(p.get("N")) for p in el.get("pontok") or []):
        el["pontok"] = _darabbol_perc(fd, el["pontok"])
    if fd["eltartam"].get("mod") == "keplet":
        fd["eltartam"].setdefault("keplet_eredeti", fd["eltartam"].get("keplet"))
    fd["felulet"]["pt_hibak"] = []
    return fd


def _darabbol_perc(fd: Dict, pontok: List[Dict]) -> List[Dict]:
    """Régi mentés üzemi (darab/él) pontjai → éltartam percben: T = N · t_g (a főidő-képletből a pont beállításán).
    A felület már csak percben kér éltartamot (a program műveletelemre optimál, nem darabra)."""
    from forgacs_opt.eltartam import darab_bol
    from forgacs_opt.muveletelem import muveletelem
    g = tisztit(fd)["geometria"]
    m = muveletelem("egyeni", g)
    ki = []
    for p in pontok:
        if not ures(p.get("T")) or ures(p.get("N")):
            ki.append(p)
            continue
        x = {v.nev: p[v.nev] for v in m.valtozok if not ures(p.get(v.nev))}
        s = darab_bol(p["N"], x, m, {**g}, p.get("t_darab"), p.get("forras", ""), p.get("megjegyzes", ""))
        uj = {k: v for k, v in p.items() if k not in ("N", "t_darab")}
        uj.update(T=s["T"], eredeti=s["eredeti"])
        ki.append(uj)
    return ki


# ---------------------------------------------------------------------- a számításhoz
def _tiszta(d: Dict, kihagy=()) -> Dict:
    return {k: v for k, v in (d or {}).items() if not ures(v) and k not in kihagy}


def tisztit(fd: Dict) -> Dict:
    """A felület állapotából betölthető feladatleíró: üres értékek és a kikapcsolt korlátok mezői nélkül."""
    kod = fd["muveletelem"]
    ki_mezok = set()
    for k in korlatok(kod):
        if not get(fd, "felulet.korlatok", {}).get(k.kod, False):
            ki_mezok |= set(sajat_mezok(k))
    kihagy = lambda resz: {u.split(".", 1)[1] for u in ki_mezok if u.startswith(resz + ".")}
    if kod == "egyeni":
        g = fd["geometria"]
        geom = {"valtozok": g.get("valtozok") or [], "segedmennyisegek": kitoltott_sorok(g.get("segedmennyisegek")),
                "foido_keplet": g.get("foido_keplet"),
                "korlat_kepletek": [{k: v for k, v in s.items() if k in ("nev", "keplet", "min", "max") and not ures(v)}
                                    for s in g.get("korlat_kepletek") or []
                                    if not ures(s.get("keplet")) and (not ures(s.get("max")) or not ures(s.get("min")))],
                "sablon": g.get("sablon")}
    else:
        geom = _tiszta(fd["geometria"])
    gz = fd["gazdasagi"]
    korl = _tiszta(fd["korlatok"], kihagy("korlatok") | {"LD_max"})      # F4: az L/D már nem korlát
    d = {"verzio": 1, "nev": fd.get("nev", ""), "muveletelem": kod, "geometria": geom,
         "gep": _tiszta(fd["gep"], kihagy("gep")), "szerszam": _tiszta(fd["szerszam"], kihagy("szerszam")),
         "korlatok": korl,
         "gazdasagi": {"K_M": gz.get("K_M"), "K_S": gz.get("K_S"), "t_cs": gz.get("t_cs"),
                       "t_mell": 0.0 if ures(gz.get("t_mell")) else gz["t_mell"]},
         "eltartam": eltartam_tiszta(fd), "referencia": referencia_tiszta(fd),
         "beallitasok": {**BEALLITAS_ALAP, **(fd.get("beallitasok") or {})}}
    if fd.get("anyag"):
        d["anyag"] = fd["anyag"]
    d["felulet"] = copy.deepcopy(fd.get("felulet", {}))
    return d


def referencia_tiszta(fd: Dict) -> Optional[Dict]:
    """A jelenlegi beállítás csak akkor kerül a feladatba, ha minden döntési változója meg van adva (opcionális adat:
    üresen nincs összevetés; részben kitöltve a felület hibát jelez)."""
    ref = fd.get("referencia") or {}
    nevek = [v.get("nev") for v in get(fd, "geometria.valtozok", []) or [] if v.get("nev")]
    if fd.get("muveletelem") != "egyeni":
        nevek = list(ref)
    if nevek and all(not ures(ref.get(n)) for n in nevek):
        return {n: ref[n] for n in nevek}
    return None


def fo_valtozo_ervenyes(fd: Dict) -> Optional[str]:
    """D4: a kijelölt fő változó, ha még döntési változó (átnevezés/törlés után a régi kijelölés eldobódik)."""
    fo = (fd.get("eltartam") or {}).get("fo_valtozo")
    nevek = [v.get("nev") for v in (fd.get("geometria") or {}).get("valtozok") or [] if v.get("nev")]
    return fo if fo and fo in nevek else None


def eltartam_tiszta(fd: Dict) -> Dict:
    el = fd["eltartam"]
    mod = el.get("mod")
    fo = {"fo_valtozo": fo_valtozo_ervenyes(fd)} if fo_valtozo_ervenyes(fd) else {}
    if mod == "pontok":
        return {"mod": "pontok", "pontok": [p for p in el.get("pontok", []) if not ures(p.get("T")) or not ures(p.get("N"))],
                "modell": el.get("modell") or "auto", "modellalkotas": el.get("modellalkotas") or "alap", **fo}
    ki = {"mod": mod, "doboz": {k: list(v) for k, v in (el.get("doboz") or {}).items()
                                if v and len(v) == 2 and not ures(v[0]) and not ures(v[1])}, **fo}
    if mod == "csalad":
        ki.update(csalad=el.get("csalad"), parameterek=_tiszta(el.get("parameterek")))
    elif mod == "keplet":
        kep = el.get("keplet")
        if not kep and el.get("keplet_eredeti"):
            # S7b [javítva, 2026-11-12]: ha csak a beírt (eredeti) képlet van meg – pl. betöltött JSON-ból –, a program-alakot
            # ugyanazzal a feldolgozással állítjuk elő, mint a képletszerkesztő (különben a számítás „képlet hiányzik”)
            from forgacs_opt.kepletatalakito import feldolgoz
            try:
                r = feldolgoz(el["keplet_eredeti"], keplet_valtozok(fd), get(fd, "felulet.keplet_nevek", {}) or {},
                              get(fd, "felulet.keplet_szamok", {}) or {})
                if not r["hiba"] and not r["hianyzo"]:
                    kep = r["vegleges"]
            except Exception:
                kep = None
        ki.update(keplet=kep, keplet_eredeti=el.get("keplet_eredeti"))
    return ki


def feladat_json(fd: Dict) -> str:
    return json.dumps(tisztit(fd), ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


# ---------------------------------------------------------------------- ponttábla (E.4)
# [MÓDOSÍTVA, 2026-10-28] az „egyseg” (perc / darab/él) és a „t_darab” oszlop kikerült: az éltartam mindig perc
TABLA_OSZLOPOK = ("eltartam", "forras", "suly", "eredeti", "megjegyzes", "hasznal")
SZAM_OSZLOPOK = ("eltartam", "suly")
OSZLOP_NEV = {"eltartam": "Éltartam", "suly": "Súly"}
# plauzibilitás (F10): a tartományon kívüli érték nem hiba, de gyanús (tipikusan elmaradt tizedesvessző) → sárga figyelmeztetés
SZOKASOS = {"vc": (10.0, 1500.0, "m/min"), "f": (0.01, 1.0, "mm/ford"), "fz": (0.005, 1.0, "mm/fog"),
            "ap": (0.05, 20.0, "mm"), "ae": (0.1, 2000.0, "mm"), "perc": (0.5, 600.0, "min"), "darab/él": (1.0, 1e6, "db")}


def szamszoveg(x) -> str:
    """Szám → a táblában megjelenő szöveg (tizedesvessző; üres érték üres szöveg, nem „None”)."""
    if ures(x):
        return ""
    return f"{float(x):.6g}".replace(".", ",")


def ponttabla(pontok: List[Dict], valt) -> pd.DataFrame:
    """A pontok a szerkeszthető táblához. A számok SZÖVEGES cellákban vannak: így a szerkesztő tizedesvesszőt és -pontot
    is elfogad (a számcella-szerkesztő egész típusú oszlopban nem engedett tizedest, és a vesszőt elnyelte), az
    értelmezést a program végzi (`tabla_ertelmez`)."""
    sorok = []
    for p in pontok:
        sorok.append({**{v: szamszoveg(p.get(v)) for v in valt},
                      "eltartam": szamszoveg(p.get("T")),
                      "forras": forras_felirat(p.get("forras")),           # D5: szabad címke (régi kód → felirat)
                      "suly": szamszoveg(p.get("suly") if not ures(p.get("suly")) else alap_suly(p.get("forras"))),
                      "eredeti": p.get("eredeti") or "", "megjegyzes": p.get("megjegyzes") or "",
                      "hasznal": bool(p.get("hasznal", True))})
    df = pd.DataFrame(sorok, columns=[*valt, *TABLA_OSZLOPOK])
    for v in (*valt, *SZAM_OSZLOPOK, "forras", "eredeti", "megjegyzes"):
        df[v] = df[v].fillna("").astype(str)
    df["hasznal"] = df["hasznal"].fillna(True).astype(bool)
    return df.reset_index(drop=True)


def _szam(x) -> Optional[float]:
    if ures(x):
        return None
    try:
        return float(str(x).replace(" ", "").replace(" ", "").replace(",", ".").strip())
    except ValueError:
        return None


def tabla_ertelmez(df: pd.DataFrame, valt, geometria: Optional[Dict] = None) -> Dict:
    """A szerkesztett tábla értelmezése soronként. Visszaad: {pontok, hibak (érvénytelen cella / hiányos sor – a sor
    kimarad), gyanus (szokatlan érték – a sor bent marad), kitoltve (a geometriából pótolt értékek)}.
    Az éltartam mindig perc. Új sor alapjai (F11): a forráscímke nem kötelező (D5: hiányzó → üres), a súly alapból 1,
    hiányzó segédmennyiség-változó (pl. ap) → az 1. lépésben megadott értéke."""
    geometria = geometria or {}
    pontok, hibak, gyanus, kitoltve = [], [], [], []
    for i, (_, s) in enumerate(df.iterrows(), 1):
        cellak = [s.get(v) for v in (*valt, "eltartam")]
        if all(ures(c) for c in cellak):
            continue                                        # teljesen üres sor
        p, rossz, hiany = {}, [], []
        for v in valt:
            x = s.get(v)
            if ures(x):
                if geometria.get(v) is not None:
                    p[v] = float(geometria[v])
                    kitoltve.append(f"{i}. sor: {v} = {szamszoveg(geometria[v])} (az 1. lépésből)")
                else:
                    hiany.append(v)
                continue
            y = _szam(x)
            if y is None or y <= 0:
                rossz.append(f"{v} = „{x}”")
            else:
                p[v] = y
        e = _szam(s.get("eltartam"))
        if ures(s.get("eltartam")):
            hiany.append("Éltartam")
        elif e is None or e <= 0:
            rossz.append(f"Éltartam = „{s.get('eltartam')}”")
        for kk in ("suly",):
            if not ures(s.get(kk)) and (_szam(s.get(kk)) is None or _szam(s.get(kk)) < 0):
                rossz.append(f"{OSZLOP_NEV[kk]} = „{s.get(kk)}”")
        if rossz:
            hibak.append(f"{i}. sor: nem értelmezhető szám – " + ", ".join(rossz) + " (pozitív szám kell; tizedesvessző és "
                         "-pont is jó).")
            continue
        if hiany:
            hibak.append(f"{i}. sor hiányos – hiányzik: " + ", ".join(hiany) + ".")
            continue
        for v in (*valt, "perc"):
            ertek = e if v == "perc" else p.get(v)
            if v in SZOKASOS and ertek is not None:
                lo, hi, egys = SZOKASOS[v]
                if not lo <= ertek <= hi:
                    nev = "Éltartam" if v == "perc" else v
                    gyanus.append(f"{i}. sor: {nev} = {szamszoveg(ertek)} {egys} szokatlan (szokásos: "
                                  f"{szamszoveg(lo)}–{szamszoveg(hi)}) – biztosan jó? Elmaradhatott a tizedesvessző.")
        forras = forras_cimke(s.get("forras"))            # D5: szabad címke, ahogy beírták
        p["T"] = e
        p.update(forras=forras, hasznal=bool(s.get("hasznal", True)) if not ures(s.get("hasznal")) else True)
        p["suly"] = _szam(s.get("suly")) if _szam(s.get("suly")) is not None else alap_suly(forras)
        for kk in ("eredeti", "megjegyzes"):
            if not ures(s.get(kk)):
                p[kk] = str(s[kk])
        pontok.append(p)
    return {"pontok": pontok, "hibak": hibak, "gyanus": gyanus, "kitoltve": kitoltve}


def tablabol(df: pd.DataFrame, valt, geometria: Optional[Dict] = None) -> List[Dict]:
    """A szerkesztett tábla → a feladat érvényes pontjai (éltartam percben)."""
    return tabla_ertelmez(df, valt, geometria)["pontok"]

def eltartam_valtozok(fd: Dict) -> tuple:
    from forgacs_opt.muveletelem import muveletelem
    kod = fd.get("muveletelem")
    if kod is None:
        return ()
    try:
        return tuple(muveletelem(kod, fd.get("geometria") if kod == "egyeni" else None).eltartam_valtozok)
    except ValueError:
        return tuple(v.get("nev") for v in get(fd, "geometria.valtozok", []) if v.get("nev"))


def keplet_valtozok(fd: Dict) -> tuple:
    """Az éltartam-képletben használható nevek: az éltartam-változók, a he (ha a képlete meg van adva), inverz alaknál
    (vc = …) T."""
    v = eltartam_valtozok(fd) + (("he",) if van_he(fd) else ())
    bal = (get(fd, "eltartam.keplet_eredeti") or "").split("=", 1)[0].strip() if "=" in (get(fd, "eltartam.keplet_eredeti") or "") else ""
    if bal.replace("{", "").replace("}", "") in ("vc", "v_c", "v"):
        v += ("T",)
    return v


def dontesi_valtozok(fd: Dict):
    from forgacs_opt.muveletelem import muveletelem
    kod = fd.get("muveletelem")
    try:
        return tuple(muveletelem(kod, fd.get("geometria") if kod == "egyeni" else None).valtozok)
    except ValueError:
        return ()


# ---------------------------------------------------------------------- általános alak: segédmennyiségek (R-terv)
def seged_sor(fd: Dict, nev: str) -> Optional[Dict]:
    return next((s for s in get(fd, "geometria.segedmennyisegek", []) or [] if s.get("nev") == nev), None)


def seged_ertek(fd: Dict, nev: str):
    s = seged_sor(fd, nev)
    return None if s is None else s.get("ertek")


def seged_beallit(fd: Dict, nev: str, ertek, egyseg: str = "", eltartam: bool = False, keplet: Optional[str] = None):
    """Állandó (ertek) vagy képletes (keplet) segédmennyiség létrehozása / frissítése."""
    g = fd.setdefault("geometria", {})
    lista = g.setdefault("segedmennyisegek", [])
    s = seged_sor(fd, nev)
    if s is None:
        s = {"nev": nev, "egyseg": egyseg, "ertek": None, "eltartam": eltartam}
        lista.append(s)
    if keplet is not None:
        s.update(keplet=keplet, eredeti=keplet, ertek=None)
    else:
        s["ertek"] = ertek
    return s


def seged_torol(fd: Dict, nev: str):
    g = fd.get("geometria") or {}
    g["segedmennyisegek"] = [s for s in g.get("segedmennyisegek") or [] if s.get("nev") != nev]


def kepletes(s: Dict) -> bool:
    """Képlettel megadott (származtatott) segédmennyiség-sor-e (a még kitöltetlen képletes sor is)."""
    return bool(s.get("keplet") or s.get("kepletes"))


def geom_ertekek(fd: Dict) -> Dict:
    """Az állandó segédmennyiségek értéke névvel (a ponttábla alapértékeihez, a katalógus-segédhez)."""
    return {s["nev"]: s["ertek"] for s in get(fd, "geometria.segedmennyisegek", []) or []
            if s.get("nev") and not ures(s.get("ertek")) and not s.get("keplet")}


def sablon_kod(fd: Dict) -> Optional[str]:
    return get(fd, "geometria.sablon")


def van_he(fd: Dict) -> bool:
    s = seged_sor(fd, "he")
    return bool(s and s.get("keplet"))

def nevek_kepletben(s: Optional[str]) -> set:
    """A képletben előforduló nevek (függvény- és állandónevek nélkül) – egyszerű szövegvizsgálat."""
    import re
    from forgacs_opt.kepletertelmezo import ALLANDOK, FUGGVENYEK
    if not s:
        return set()
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(s))) - set(FUGGVENYEK) - set(ALLANDOK) - {"e"}


def ismert_nevek(fd: Dict) -> set:
    g = fd.get("geometria") or {}
    return ({v["nev"] for v in g.get("valtozok") or [] if v.get("nev")}
            | {s["nev"] for s in g.get("segedmennyisegek") or [] if s.get("nev")})


def korlat_ismeretlen_nevek(fd: Dict) -> List[str]:
    """A korlátképletekben használt, de még meg nem adott nevek (pl. n_max, kc11) – a 2. lépés értéket kér rájuk."""
    ismert = ismert_nevek(fd)
    ki: List[str] = []
    for s in get(fd, "geometria.korlat_kepletek", []) or []:
        for n in sorted(nevek_kepletben(s.get("keplet"))):
            if n not in ismert and n not in ki and n != "T":          # T: célzott hibaüzenet (kotelezo.hibak)
                ki.append(n)
    return ki


def korlat_T_ben(fd: Dict) -> List[str]:
    """A korlátképletek közül azok neve, amelyek az éltartamot (T) használják – ez nem korlátképlet, hanem az
    éltartam-tartomány dolga [javítva, 2026-11-12: eddig „„T” értéke” hiányként jelent meg]."""
    return [s.get("nev") or s.get("keplet") for s in get(fd, "geometria.korlat_kepletek", []) or []
            if "T" in nevek_kepletben(s.get("keplet"))]


def kozep_ertekek(fd: Dict) -> Dict[str, float]:
    """A döntési változók tartományának (mértani) közepe + az állandók + a kiszámítható képletes mennyiségek – a
    korlátképletek „most mennyi?” próbaszámításához (2. lépés)."""
    from forgacs_opt.kepletertelmezo import Keplet, KepletHiba
    g = fd.get("geometria") or {}
    ert = {v["nev"]: float(np.sqrt(v["min"] * v["max"])) for v in g.get("valtozok") or []
           if v.get("nev") and not ures(v.get("min")) and not ures(v.get("max")) and v["min"] > 0 and v["max"] > 0}
    ert.update(geom_ertekek(fd))
    szarm = [s for s in g.get("segedmennyisegek") or [] if s.get("nev") and s.get("keplet")]
    for _ in range(len(szarm)):
        uj = False
        for s in szarm:
            if s["nev"] in ert:
                continue
            try:
                k = Keplet(s["keplet"], tuple(ert))
                ert[s["nev"]] = float(k(**{n: ert[n] for n in k.hasznalt}))
                uj = True
            except (KepletHiba, ValueError, TypeError):
                pass
        if not uj:
            break
    return ert


def seged_csoportok(fd: Dict) -> Dict[str, List[str]]:
    """Az állandó segédmennyiségek csoportja a felületen: „feladat” (a főidőhöz, az éltartamhoz – 1. lépés), „korlat”
    (csak a korlátképletekhez – 2. lépés, a korlát mellett), „colding” (csak a he-képlethez – 3. lépés)."""
    g = fd.get("geometria") or {}
    sg = g.get("segedmennyisegek") or []
    allando = [s["nev"] for s in sg if s.get("nev") and not kepletes(s)]
    szarm = {s["nev"]: nevek_kepletben(s.get("eredeti") or s.get("keplet")) for s in sg if s.get("nev") and s.get("keplet")}

    def kibont(nevek):
        ki, sor = set(), list(nevek)
        while sor:
            n = sor.pop()
            if n in ki:
                continue
            ki.add(n)
            sor += list(szarm.get(n, ()))
        return ki

    foido = kibont(nevek_kepletben(g.get("foido_eredeti") or g.get("foido_keplet")))
    korl = kibont(set().union(*[nevek_kepletben(s.get("eredeti") or s.get("keplet"))
                                for s in g.get("korlat_kepletek") or []] or [set()]))
    he = kibont(szarm.get("he", set())) if "he" in szarm else set()
    elt = {s["nev"] for s in sg if s.get("eltartam")}
    ki = {"feladat": [], "korlat": [], "colding": []}
    for n in allando:
        if n in foido or n in elt or n not in korl | he:
            ki["feladat"].append(n)
        elif n in korl:
            ki["korlat"].append(n)
        else:
            ki["colding"].append(n)
    return ki