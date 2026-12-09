"""Feladatleíró fájl (D-terv D.8): a felület és a parancssor ugyanazt a sémát menti és tölti → a futás reprodukálható.

Séma (verzio = 1):
{
  "verzio": 1,
  "muveletelem": "hosszesztergalas" | "furas" | "homlokmaras" | "egyeni",
  "geometria":  {...}                                  a műveletelem geometria-mezői (pl. D, L, ap)
  "gep":        {"P_max", "eta", "n_min", "n_max", "f_min", "f_max", "F_max", "M_max", "vf_max"}
  "szerszam":   {...}                                  forgacs_opt.muveletelem.Szerszamadat mezői (opcionális)
  "korlatok":   {"Ra_max", "T_min", "T_max", "LD_max"} (opcionális)
  "gazdasagi":  {"K_M", "K_S", "t_cs", "t_mell"}
  "eltartam":   {"mod": "pontok", "pontok": [{"vc", "f", "ap", "T", "forras" (szabad, nem kötelező címke – D5), "eredeti",
                                               "suly" (alap 1), "hasznal",
                                               "megjegyzes"}, …], "modell": "auto" | "loglin" | "colding" | "gp" | "rbf",
                "modellalkotas": "alap" | "szimbolikus",       (szimbolikus: szabad szimbolikus regresszió, SZ-TERV)
                "fo_valtozo": "vc"}  (opcionális, D4: a fő, sebesség jellegű döntési változó – alapból a „vc”, ha van,
                                       különben az első döntési változó; mindhárom módban)
              | {"mod": "csalad", "csalad": "kiterjesztett_taylor" | "egyszeru_taylor" | "colding",
                 "parameterek": {...}, "doboz": {"vc": [min, max], …}}
              | {"mod": "keplet", "keplet": "T = …", "doboz": {...}}
  "referencia": {"vc": …, "f": …} (opcionális – a jelenleg használt beállítás)
  "beallitasok": {"seed": 1, "megoldo": "auto", "ervenyesseg": "burok" | "doboz" | "jelzes", "ovatos": false, "z": 1,
                  "ovatos_valoszinuseg": 0.84 (opcionális; ha megadva, z = Φ⁻¹(p) – elsőbbsége van), "rogzitett": {}}
}
"""
from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd

from .eltartam import (ColdingEltartam, KepletModell, egyszeru_taylor, hozzaad, kiterjesztett_taylor, pont,
                       uj_ponttabla)
from .folyamat import Gazdasagi, Gep
from .muveletelem import Korlatadat, Szerszamadat, muveletelem
from .optimum import OptFeladat

VERZIO = 1
# a meg nem adott gépadat gyakorlatilag nem korlátoz (n_min 1 1/min, f 0,01–10 mm/ford); a P_max és az η csak a Kienzle-pár
# megadásakor (teljesítménykorlát) számít – E-terv: rejtett korlát ne legyen [n_min alapértéke 50 → 1, 2026-10-25]
GEP_ALAP = {"P_max": 15.0, "eta": 0.8, "n_min": 1.0, "n_max": 4000.0, "f_min": 0.01, "f_max": 10.0}


def _szukit(osztaly, d: Dict) -> Dict:
    nevek = {f.name for f in fields(osztaly)}
    return {k: v for k, v in (d or {}).items() if k in nevek}


def _doboz(d) -> Dict:
    ki = {}
    for k, v in (d or {}).items():
        lo, hi = _szam(v[0], f"az érvényességi tartomány ({k}) alsó határa"), _szam(v[1], f"az érvényességi tartomány ({k}) felső határa")
        if not 0 < lo < hi:
            raise ValueError(f"Az érvényességi tartomány ({k}) érvénytelen: 0 < legkisebb < legnagyobb kell.")
        ki[k] = (lo, hi)
    return ki


def _szam(x, mi: str) -> float:
    """Szám a feladatleíróból – érthető hibaüzenettel (a parancssori JSON-ban szöveg is állhat)."""
    try:
        v = float(str(x).replace(",", ".")) if isinstance(x, str) else float(x)
    except (TypeError, ValueError):
        raise ValueError(f"Nem szám: {mi} = {x!r}.") from None
    if not np.isfinite(v):
        raise ValueError(f"Nem véges szám: {mi}.")
    return v


ERVENYESSEG = ("burok", "doboz", "jelzes")


def _keplet_hihetoseg(modell, m, geom, sz, gep, n: int = 400, fo: str = "vc"):
    """„Saját képlet” út, S5: hihetőség a döntési változók tartományában (az érvényességi doboz, ha meg van adva):
    T pozitív és véges-e, és csökken-e a fő változóval (alapból vc – D4). Csak figyelmeztet (a nem monoton képlet lehet
    szándékos)."""
    try:
        g = m.geometria(geom)
        hat = m.keresesi_hatarok(g, sz, gep)
    except Exception:
        return []
    rng = np.random.default_rng(0)
    x = {k: np.exp(rng.uniform(np.log(lo), np.log(hi), n))
         for k, (lo, hi) in ((k, modell.doboz.get(k, h)) for k, h in hat.items())}
    with np.errstate(all="ignore"):
        try:
            l1 = np.asarray(modell.lnT(m.eltartam_bemenet(x, g, sz)), float)
        except Exception:
            return []
        ki = []
        rossz = ~np.isfinite(l1)
        if rossz.any():
            ki.append(f"Az éltartam-képlet a döntési változók tartományának {100 * rossz.mean():.0f}%-ában nem ad pozitív, "
                      "véges éltartamot – ellenőrizd a képletet és az érvényességi tartományt.")
        if fo in x:
            l2 = np.asarray(modell.lnT(m.eltartam_bemenet({**x, fo: x[fo] * 1.01}, g, sz)), float)
            jo = np.isfinite(l1) & np.isfinite(l2)
            if jo.any() and np.mean(l2[jo] > l1[jo] + 1e-12) > 0.05:
                mivel = "a vágósebességgel" if fo == "vc" else f"a(z) {fo} fő változóval"
                ki.append(f"Az éltartam-képlet szerint a tartomány {100 * np.mean(l2[jo] > l1[jo] + 1e-12):.0f}%-án NŐ az "
                          f"éltartam {mivel} – a forgácsolásban ez szokatlan (pl. élrátét-tartomány); ellenőrizd "
                          "a képletet.")
    return ki


def gazdasagi_kulcsok(d: Dict) -> Dict:
    """A dolgozat jelölése szerinti „K_sz” kulcs is elfogadott a „K_S” (élköltség) helyett (CLAUDE.md Y5, 2026-11-17);
    a belső és a mentett kulcs a K_S marad. Helyben módosít, és visszaadja a szótárt."""
    gz = d.get("gazdasagi")
    if isinstance(gz, dict) and gz.get("K_S") is None and gz.get("K_sz") is not None:
        gz["K_S"] = gz.pop("K_sz")
    return d


def _ellenoriz(d: Dict, m) -> None:
    """A feladatleíró tartalmi ellenőrzése (felület és parancssor közös kapuja): gazdasági adatok, jelenlegi beállítás,
    beállítások. ValueError érthető magyar üzenettel."""
    gazdasagi_kulcsok(d)
    gz = d.get("gazdasagi") or {}
    for k, nev in (("K_M", "gépóradíj (K_M)"), ("K_S", "élköltség (K_S)"), ("t_cs", "szerszámcsere-idő (t_cs)")):
        if gz.get(k) is None:
            raise ValueError(f"Hiányzik a(z) {nev}.")
    if _szam(gz["K_M"], "a gépóradíj (K_M)") <= 0:
        raise ValueError("A gépóradíj (K_M) pozitív kell legyen.")
    for k, nev in (("K_S", "élköltség (K_S)"), ("t_cs", "szerszámcsere-idő (t_cs)"), ("t_mell", "mellékidő (t_mell)")):
        if gz.get(k) is not None and _szam(gz[k], f"a(z) {nev}") < 0:
            raise ValueError(f"A(z) {nev} nem lehet negatív.")
    ref = d.get("referencia")
    if ref:
        hiany = [v.nev for v in m.valtozok if ref.get(v.nev) is None]
        if hiany:
            raise ValueError("A jelenlegi beállításnál minden döntési változót meg kell adni (hiányzik: "
                             + ", ".join(hiany) + ") – vagy hagyd üresen az egészet.")
        for v in m.valtozok:
            if _szam(ref[v.nev], f"a jelenlegi beállítás {v.nev}-értéke") <= 0:
                raise ValueError(f"A jelenlegi beállítás {v.nev}-értéke pozitív kell legyen.")
    b = d.get("beallitasok") or {}
    if b.get("ervenyesseg", "burok") not in ERVENYESSEG:
        raise ValueError(f"Ismeretlen érvényességi mód: {b['ervenyesseg']!r} (burok, doboz, jelzes).")
    try:
        int(b.get("seed", 1))
    except (TypeError, ValueError):
        raise ValueError(f"A véletlenszám-mag (seed) egész szám kell legyen, nem {b.get('seed')!r}.") from None
    if _szam(b.get("z", 1.0), "az óvatossági szorzó (z)") < 0:
        raise ValueError("Az óvatos optimum z-szorzója nem lehet negatív (z = 0: a modell középértéke).")
    if b.get("ovatos_valoszinuseg") is not None:
        p = _szam(b["ovatos_valoszinuseg"], "az óvatos optimum valószínűsége")
        if not 0.5 <= p < 1:
            raise ValueError("Az óvatos optimum valószínűsége 0,5 és 1 közé essen (pl. 0,84; 0,90; 0,95) – 0,5 a modell "
                             "középértéke.")
    k = d.get("korlatok") or {}
    if k.get("T_min") is not None and k.get("T_max") is not None and k["T_min"] > k["T_max"]:
        raise ValueError("Az éltartam-tartomány érvénytelen: a legkisebb éltartam (T_min) nagyobb a legnagyobbnál (T_max).")


def betolt(forras: Union[str, Path, Dict]):
    """Visszaad: (OptFeladat, ModellEredmeny vagy None, referencia vagy None, megoldó, üzenetek)."""
    d = forras if isinstance(forras, dict) else json.loads(Path(forras).read_text(encoding="utf-8"))
    if d.get("verzio", VERZIO) > VERZIO:
        raise ValueError(f"A feladatleíró újabb verziójú ({d['verzio']}), mint amit a program ismer ({VERZIO}).")
    m = muveletelem(d["muveletelem"], d.get("geometria"))
    _ellenoriz(d, m)
    geom = dict(d.get("geometria", {}))
    gep = Gep(**{**GEP_ALAP, **_szukit(Gep, d.get("gep", {}))})
    sz = Szerszamadat(**_szukit(Szerszamadat, d.get("szerszam", {})))
    korl = Korlatadat(**_szukit(Korlatadat, d.get("korlatok", {})))
    gz = d["gazdasagi"]
    gazd = Gazdasagi(K_M=float(gz["K_M"]), K_S=float(gz["K_S"]), t_cs=float(gz["t_cs"]), t_mell=float(gz.get("t_mell") or 0.0))
    b = d.get("beallitasok", {})
    el = d["eltartam"]
    uzenet, me, pontok = [], None, None
    from .eltartam.modell import fo_valtozo
    fo, fo_uz = fo_valtozo([v.nev for v in m.valtozok], el.get("fo_valtozo") or None)        # D4 (S58)
    rog = dict(b.get("rogzitett", {}))
    mod = el["mod"]
    if mod == "pontok":
        from .eltartam import darab_bol
        from .modellalkotas import modellt_epit
        sorok = []
        for i, p in enumerate(el.get("pontok") or [], 1):
            if p.get("T") is None and p.get("N") is None:
                raise ValueError(f"A(z) {i}. pontnál hiányzik az éltartam (T, perc).")
            for k in ("T", "N", "suly", *m.eltartam_valtozok):
                if p.get(k) is not None:
                    p = {**p, k: _szam(p[k], f"a(z) {i}. pont {k}-értéke")}
            if p.get("T") is None and p.get("N") is not None:
                # üzemi adat: élenként N darab → T = N · t_g (a műveletelem főidejéből vagy a megadott t_darab-ból)
                x = {v.nev: p[v.nev] for v in m.valtozok}
                g_p = {**geom, **{k: p[k] for k in m.eltartam_valtozok if k in p and k not in x}}
                s = darab_bol(p["N"], x, m, g_p, p.get("t_darab"), p.get("forras", ""), p.get("megjegyzes", ""))
                if p.get("suly") is not None:
                    s["suly"] = float(p["suly"])
                s["hasznal"] = bool(p.get("hasznal", True))
                sorok.append(s)
            else:
                sorok.append(pont({k: p[k] for k in m.eltartam_valtozok if p.get(k) is not None}, p["T"],
                                  p.get("forras", ""), p.get("eredeti", ""), p.get("suly"), p.get("megjegyzes", ""),
                                  p.get("hasznal", True)))
        tabla = hozzaad(uj_ponttabla(m.eltartam_valtozok), sorok)
        kenysz = el.get("modell") if el.get("modell") not in (None, "auto") else None
        me = modellt_epit(tabla, m, geom, sz, kenyszeritett=kenysz, seed=int(b.get("seed", 1)),
                          mod=el.get("modellalkotas") or "alap", fo_valtozo=el.get("fo_valtozo") or None)
        modell = me.modell
        uzenet += me.uzenetek
        pontok = me.tabla
        for k, v in me.allando.items():
            if any(x.nev == k for x in m.valtozok):
                rog.setdefault(k, v)
    elif mod == "csalad":
        p = el["parameterek"]
        cs = el["csalad"]
        elotolas = "fz" if m.kod == "homlokmaras" or any(v.nev == "fz" for v in m.valtozok) else "f"
        if cs == "kiterjesztett_taylor":
            modell = kiterjesztett_taylor(p["Cv"], p["m"], p.get("yv", 0.0), p.get("xv", 0.0), _doboz(el.get("doboz")),
                                          elotolas=elotolas)
        elif cs == "egyszeru_taylor":
            modell = egyszeru_taylor(p["C_T"], p["m"], _doboz(el.get("doboz")))
        elif cs == "colding":
            modell = ColdingEltartam(p["K"], p["H"], p["M"], p["N0"], p["L"], _doboz(el.get("doboz")))
        else:
            raise ValueError(f"Ismeretlen éltartam-család: {cs!r}")
    elif mod == "keplet":
        van_he = m.kod == "hosszesztergalas" or (hasattr(m, "van_he") and m.van_he())
        megengedett = tuple(m.eltartam_valtozok) + (("he",) if van_he else ())
        if not el.get("keplet"):
            raise ValueError("Az éltartam-képlet hiányzik vagy nem értelmezhető – javítsd a képletet (a hiba oka a "
                             "képletmező alatt látszik).")
        modell = KepletModell(el["keplet"], megengedett, _doboz(el.get("doboz")))
        hih = _keplet_hihetoseg(modell, m, geom, sz, gep, fo=fo)
        uzenet += ([fo_uz] if fo_uz and hih else []) + hih
    else:
        raise ValueError(f"Ismeretlen éltartam-bemeneti mód: {mod!r} (pontok, csalad, keplet)")
    # óvatos optimum: a valószínűség (ha megadták) elsőbbséget kap a z-vel szemben (javaslat 7): z = Φ⁻¹(p)
    z = float(b.get("z", 1.0))
    if b.get("ovatos_valoszinuseg") is not None:
        from .optimum import z_valoszinusegbol
        z = z_valoszinusegbol(_szam(b["ovatos_valoszinuseg"], "az óvatos optimum valószínűsége"))
    fel = OptFeladat(m, geom, gep, gazd, modell, sz, korl, ervenyesseg=b.get("ervenyesseg", "burok"),
                     ovatos=bool(b.get("ovatos", False)), z=z, rogzitett=rog, pontok=pontok,
                     seed=int(b.get("seed", 1)), fo_valtozo=fo)
    return fel, me, d.get("referencia"), b.get("megoldo", "auto"), uzenet


def feladat_dict(muveletelem_kod: str, geometria: Dict, gep: Gep, gazd: Gazdasagi, eltartam: Dict,
                 szerszam: Optional[Szerszamadat] = None, korlat: Optional[Korlatadat] = None,
                 referencia: Optional[Dict] = None, beallitasok: Optional[Dict] = None) -> Dict:
    """A felület állapotából feladatleíró szótár (mentéshez)."""
    def tiszta(d):
        return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items() if v is not None}
    return {"verzio": VERZIO, "muveletelem": muveletelem_kod, "geometria": tiszta(geometria), "gep": tiszta(asdict(gep)),
            "szerszam": tiszta(asdict(szerszam)) if szerszam else {}, "korlatok": tiszta(asdict(korlat)) if korlat else {},
            "gazdasagi": asdict(gazd), "eltartam": eltartam, "referencia": referencia, "beallitasok": beallitasok or {}}


def pontok_listaja(tabla: pd.DataFrame, valtozok) -> list:
    oszl = [*valtozok, "T", "forras", "eredeti", "suly", "hasznal", "megjegyzes"]
    ki = []
    for _, s in tabla.iterrows():
        d = {}
        for k in oszl:
            if k in s and not (isinstance(s[k], float) and np.isnan(s[k])):
                v = s[k]
                d[k] = v.item() if hasattr(v, "item") else v
        ki.append(d)
    return ki


def ment(d: Dict, fajl: Union[str, Path]):
    Path(fajl).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
