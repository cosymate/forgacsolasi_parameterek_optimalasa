"""Megoldó-portfólió (B8): több megoldó ugyanarra a feladatra, automatikus ajánlás, egyezés-ellenőrzés.

    megold(feladat, szerszam, gep, gazd, cel, megoldo="auto")

megoldo:
    "ga" | "pso" | "egzakt" | "racs"  – egyetlen megoldó (a könyvtár alapja a "ga": az arany kimenet ezzel készült)
    "auto"  – GA és PSO azonos seeddel; ha a feladat log-konvex (hatványfüggvényes modellek), az egzakt megoldó is
    "mind"  – mint az "auto", plusz a rácskeresés

Választási szabály, célfüggvényenként KÜLÖN: (1) megengedett megoldás előbb; (2) kisebb célfüggvény-érték; (3) ha a
relatív eltérés ≤ 0,01% („egyező”), az egzakt ajánlott, ha van, különben a kevesebb kiértékelést igénylő.
Egyezés-ellenőrzés (futásidejű önellenőrzés – a két független metaheurisztika egyezése): ha a legnagyobb eltérés a
legjobbtól > 0,01%, a GA és a PSO 3 további seeddel újrafut, és megoldónként a legjobb marad. Utána: ≤ 0,01% „egyezik”,
≤ 0,1% „kis eltérés”, különben „nem egyezik” (figyelmeztetés: az eredmény bizonytalan).
A dolgozatban: „algoritmus-portfólió” – a „no free lunch” elv gyakorlati kezelése.
"""
from __future__ import annotations

import time
from typing import Optional

from .genetikus import GABeallitas
from .optimalizalas import optimalizal
from .raj import PSOBeallitas
from .tobbfogas import TobbfogasosFeladat, optimalizal_tobbfogas

EGYEZES = 0.01          # %
KIS_ELTERES = 0.1       # %
TOVABBI_SEEDEK = 3
NEV = {"ga": "GA", "pso": "PSO", "egzakt": "Egzakt", "racs": "Rács", "cellas": "Cellás rács"}
SZTOCHASZTIKUS = ("ga", "pso")
EGYEZES_SZOVEG = {"egyezik": "a megoldók egyeznek ✓", "kis eltérés": "kis eltérés a megoldók között (≤ 0,1%)",
                  "nem egyezik": "a megoldók nem egyeznek – az eredmény bizonytalan"}


def log_konvex(szerszam) -> bool:
    """A feladat hatványfüggvényes-e (az egzakt megoldó alkalmazható-e)."""
    from .egzakt import ellenoriz
    try:
        ellenoriz(szerszam)
        return True
    except ValueError:
        return False


def _beallitas(megoldo, seed):
    return {"ga": GABeallitas(seed=seed), "pso": PSOBeallitas(seed=seed)}.get(megoldo)


def futtat_egy(megoldo, feladat, szerszam, gep, gazd, cel="K", seed: Optional[int] = 1):
    """Egyetlen megoldó futtatása (egy- vagy többfogásos feladat); az eredmény kiegészül: megoldo, seed, ido."""
    t0 = time.perf_counter()
    opciok = {"beallitas": _beallitas(megoldo, seed)} if megoldo in SZTOCHASZTIKUS else {}
    if isinstance(feladat, TobbfogasosFeladat):
        e = optimalizal_tobbfogas(feladat, szerszam, gep, gazd, cel=cel, modszer=megoldo, **opciok)
    else:
        e = optimalizal(feladat, szerszam, gep, gazd, cel=cel, modszer=megoldo, **opciok)
    if e is not None:
        e.update(megoldo=megoldo, seed=seed if megoldo in SZTOCHASZTIKUS else None, ido=time.perf_counter() - t0)
    return e


def _elteres(a, b):
    """Relatív eltérés %-ban (b a viszonyítási alap)."""
    return 100.0 * (a - b) / abs(b)


def valaszt(eredmenyek: dict, cel: str):
    """Az ajánlott megoldó neve a választási szabály szerint (None, ha egyik sem adott megengedett megoldást)."""
    jok = {m: e for m, e in eredmenyek.items() if e is not None}
    if not jok:
        return None
    legjobb = min(e[cel] for e in jok.values())
    egyezok = [m for m, e in jok.items() if _elteres(e[cel], legjobb) <= EGYEZES]
    if "egzakt" in egyezok:
        return "egzakt"
    return min(egyezok, key=lambda m: (jok[m].get("kiertekelesek", float("inf")), jok[m][cel]))


def _max_elteres(eredmenyek, cel):
    jok = [e[cel] for e in eredmenyek.values() if e is not None]
    if len(jok) < 2:
        return 0.0
    return _elteres(max(jok), min(jok))


def megold(feladat, szerszam, gep, gazd, cel: str = "K", megoldo: str = "auto", seed: Optional[int] = 1) -> dict:
    """Visszaad: {'eredmenyek': {megoldó: eredmény vagy None}, 'ajanlott': név vagy None, 'egyezes': 'egyezik' |
    'kis eltérés' | 'nem egyezik' | None (egy megoldónál), 'max_elteres_pct', 'ujrafuttatva' (bool), 'indoklas',
    'osszevetes': [soronként: megoldó, cél, eltérés %, kiértékelés, idő, seed], 'nem_alkalmazhato': {megoldó: ok}}."""
    nem_alk = {}
    if megoldo in ("auto", "mind"):
        jeloltek = ["ga", "pso"]
        if log_konvex(szerszam):
            jeloltek.append("egzakt")
        else:
            nem_alk["egzakt"] = "a feladat nem log-konvex (pl. Colding-modell) – egzakt út nincs"
        if megoldo == "mind":
            jeloltek.append("racs")
    elif megoldo in NEV:
        jeloltek = [megoldo]
        if megoldo == "egzakt" and not log_konvex(szerszam):
            return {"eredmenyek": {"egzakt": None}, "ajanlott": None, "egyezes": None, "max_elteres_pct": 0.0,
                    "ujrafuttatva": False, "osszevetes": [], "indoklas": "",
                    "nem_alkalmazhato": {"egzakt": "a feladat nem log-konvex – egzakt út nincs"}}
    else:
        raise ValueError(f"Ismeretlen megoldó: {megoldo!r} (auto, mind, {', '.join(NEV)})")

    eredm = {m: futtat_egy(m, feladat, szerszam, gep, gazd, cel, seed) for m in jeloltek}
    ujra = False
    if len(jeloltek) > 1 and _max_elteres(eredm, cel) > EGYEZES and seed is not None:
        ujra = True
        for m in SZTOCHASZTIKUS:
            for s in range(seed + 1, seed + 1 + TOVABBI_SEEDEK):
                e = futtat_egy(m, feladat, szerszam, gep, gazd, cel, s)
                if e is not None and (eredm[m] is None or e[cel] < eredm[m][cel]):
                    eredm[m] = e
    ajanlott = valaszt(eredm, cel)
    max_el = _max_elteres(eredm, cel)
    egyezes = None
    if len(jeloltek) > 1 and ajanlott is not None:
        egyezes = "egyezik" if max_el <= EGYEZES else "kis eltérés" if max_el <= KIS_ELTERES else "nem egyezik"
    osszevetes = []
    if ajanlott is not None:
        ref = eredm[ajanlott][cel]
        for m in jeloltek:
            e = eredm[m]
            osszevetes.append({"megoldo": NEV[m], cel: e[cel] if e else None,
                               "elteres_pct": _elteres(e[cel], ref) if e else None,
                               "kiertekelesek": e.get("kiertekelesek") if e else None,
                               "ido_s": e.get("ido") if e else None, "seed": e.get("seed") if e else None,
                               "ajanlott": m == ajanlott})
    return {"eredmenyek": eredm, "ajanlott": ajanlott, "egyezes": egyezes, "max_elteres_pct": max_el,
            "ujrafuttatva": ujra, "osszevetes": osszevetes, "indoklas": indoklas(eredm, ajanlott, cel),
            "nem_alkalmazhato": nem_alk}


def indoklas(eredm: dict, ajanlott: Optional[str], cel: str) -> str:
    """Rövid szöveges indoklás az ajánláshoz (tizedesvesszővel)."""
    if ajanlott is None:
        return "Egyik megoldó sem talált megengedett megoldást."
    a = eredm[ajanlott]
    masok = {m: e for m, e in eredm.items() if e is not None and m != ajanlott}
    if not masok:
        return f"{NEV[ajanlott]}: az egyetlen futtatott megoldó."
    reszek = []
    for m, e in masok.items():
        d = _elteres(e[cel], a[cel])
        d = 0.0 if abs(d) < 5e-5 else d
        s = f"{NEV[m]} {'egyező' if d <= EGYEZES else 'rosszabb'}: {d:+.4f}%".replace("-", "−")
        if a.get("kiertekelesek") and e.get("kiertekelesek"):
            ezres = lambda x: f"{int(x):,}".replace(",", " ")
            s += f"; kiértékelés {ezres(e['kiertekelesek'])} vs {ezres(a['kiertekelesek'])}"
        reszek.append(s)
    alap = f"Ajánlott: {NEV[ajanlott]} – " + " | ".join(reszek)
    if ajanlott == "egzakt":
        alap += " (log-konvex feladat: az egzakt megoldás a globális optimum)"
    elif all(_elteres(e[cel], a[cel]) <= EGYEZES for e in masok.values()):
        alap += " (egyező eredmény mellett a kevesebb kiértékelést igénylő)"
    return alap.replace(".", ",")
