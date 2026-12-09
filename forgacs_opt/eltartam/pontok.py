"""Az egységes ponttábla (D-terv D.4/C és „Az egységes ponttábla” szakasz) és a bemeneti segédek.

A felhasználó NEM ezt tölti ki közvetlenül: a segédek (közvetlen éltartam, darab/él, katalógus + korrekciós táblázat,
mérés) ide alakítanak. Oszlopok:
    id · a műveletelem éltartam-változói (pl. vc, f, ap) · T [min] · forras (SZABAD, nem kötelező címke – D5) ·
    eredeti (a beírt nyers adat szövegesen) · suly (alap 1) · hasznal (bool) · megjegyzes
Számított (a modellalkotás során): ln-értékek, burokba tartozás, LOO-maradék.

D5 (CLAUDE.md, 2026-11-24; S60): a forrás a számításban csak két dologra kell: (1) a forráscsoportok szinteltérésének
jelzésére (S26 – a csoport a címke) és (2) a nyomon követésre. Ezért a kötött forráslista helyett szabad címke, és a súly
alapból 1. A katalógus-segéd korrekcióval SZÁRMAZTATOTT pontjai is 1 súlyt kapnak (S43 MÓDOSÍTVA, 2026-11-27: a korábbi
0,5-ös felezés nem volt megalapozott; a címke „katalógus – származtatott” marad, a felhasználó a súlyt átírhatja). A régi
kódok (FORRASOK) címkeként továbbra is betölthetők; súly nélkül 1 kerül be, a felületen és az üzenetekben magyar
felirattal (REGI_FORRAS_FELIRAT).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

FORRASOK = ("katalogus", "katalogus-szarmaztatott", "uzem", "kalkulator", "meres", "irodalom")   # régi kódok (D5 előtt)
ALAPSULY = {"katalogus": 1.0, "katalogus-szarmaztatott": 1.0, "uzem": 1.0, "kalkulator": 1.0, "meres": 1.0,
            "irodalom": 1.0}                                         # régi kódok; S43 MÓDOSÍTVA (2026-11-27): mind 1
REGI_FORRAS_FELIRAT = {"katalogus": "katalógus", "katalogus-szarmaztatott": "katalógus – származtatott", "uzem": "üzemi",
                       "kalkulator": "kalkulátor", "meres": "mérés", "irodalom": "irodalom"}
KATALOGUS, SZARMAZTATOTT = "katalógus", "katalógus – származtatott"      # a katalógus-segéd címkéi
SZARMAZTATOTT_SULY = 1.0                                                 # S43 MÓDOSÍTVA, 2026-11-27 (korábban 0,5)
ALAP_OSZLOPOK = ("T", "forras", "eredeti", "suly", "hasznal", "megjegyzes")


def forras_cimke(forras) -> str:
    """A forráscímke egységes alakja: szöveg, szélein szóköz nélkül; hiányzó → üres."""
    if forras is None or (isinstance(forras, float) and np.isnan(forras)):
        return ""
    return str(forras).strip()


def forras_felirat(forras) -> str:
    """A címke megjelenítése: a régi kód magyar felirata, egyébként maga a címke."""
    c = forras_cimke(forras)
    return REGI_FORRAS_FELIRAT.get(c, c)


def alap_suly(forras) -> float:
    """Súly, ha a pontnál nincs megadva: 1 (a régi „katalogus-szarmaztatott” kódnál is – S43 MÓDOSÍTVA, 2026-11-27)."""
    return ALAPSULY.get(forras_cimke(forras), 1.0)


def szarmaztatott(forras) -> bool:
    return forras_cimke(forras) in ("katalogus-szarmaztatott", SZARMAZTATOTT)


def katalogusbol(forras) -> bool:
    """Katalógusból (vagy abból származtatva) jött-e a pont – a régi kódokkal és az új címkékkel is."""
    return forras_cimke(forras) in ("katalogus", "katalogus-szarmaztatott", KATALOGUS, SZARMAZTATOTT)


def uj_ponttabla(valtozok: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=["id", *valtozok, *ALAP_OSZLOPOK])


def pont(valtozo_ertekek: Dict[str, float], T: float, forras: str = "", eredeti: str = "",
         suly: Optional[float] = None, megjegyzes: str = "", hasznal: bool = True) -> Dict:
    """Egy pont. A forrás szabad, nem kötelező címke (D5); a súly alapból 1 (lásd `alap_suly`)."""
    forras = forras_cimke(forras)
    return {**valtozo_ertekek, "T": float(T), "forras": forras, "eredeti": eredeti,
            "suly": alap_suly(forras) if suly is None else float(suly), "hasznal": bool(hasznal), "megjegyzes": megjegyzes}


def hozzaad(tabla: pd.DataFrame, pontok: Iterable[Dict]) -> pd.DataFrame:
    uj = pd.DataFrame(list(pontok))
    t = pd.concat([tabla, uj], ignore_index=True) if len(tabla) else uj
    t["id"] = np.arange(1, len(t) + 1)
    return t[["id"] + [c for c in t.columns if c != "id"]]


# ---------------------------------------------------------------------- bemeneti segédek
def darab_bol(N: float, x: Dict[str, float], muveletelem, geometria: Dict, t_darab: Optional[float] = None,
              forras: str = "", megjegyzes: str = "") -> Dict:
    """Üzemi adat: élenként N darab → T = N · t_g (csak a forgácsolási idő számít). A darabonkénti forgácsolási időt
    a műveletelem főidő-képlete adja a megadott geometriából, vagy a felhasználó felülírja (t_darab)."""
    g = muveletelem.geometria(geometria)
    t = float(muveletelem.foido({k: np.asarray(v, float) for k, v in x.items()}, g)) if t_darab is None else t_darab
    v = muveletelem.eltartam_bemenet(x, g)
    v = {k: float(v[k]) for k in muveletelem.eltartam_valtozok if k in v}
    eredeti = f"{N:g} db/él × t_g {t:.4f} min".replace(".", ",")
    return pont(v, N * t, forras, eredeti, megjegyzes=megjegyzes)


def korrekcios_szorzo(T, tabla: Dict[float, float]):
    """Éltartam-korrekciós szorzó k(T) a táblázatból (T → vc-szorzó), lépcsők között ln k – ln T-ben lineárisan,
    a táblán kívül a két szélső szakasz meghosszabbításával."""
    Ts = np.array(sorted(tabla), dtype=float)
    ks = np.array([tabla[t] for t in sorted(tabla)], dtype=float)
    lt, lk = np.log(Ts), np.log(ks)
    x = np.log(np.asarray(T, dtype=float))
    ki = np.interp(x, lt, lk)
    bal = x < lt[0]
    jobb = x > lt[-1]
    ki = np.where(bal, lk[0] + (x - lt[0]) * (lk[1] - lk[0]) / (lt[1] - lt[0]), ki)
    ki = np.where(jobb, lk[-1] + (x - lt[-1]) * (lk[-1] - lk[-2]) / (lt[-1] - lt[-2]), ki)
    return np.exp(ki)


def katalogus_bol(vc_ref: float, T_ref: float, egyeb: Dict[str, float], korrekcio: Optional[Dict[float, float]] = None,
                  T_ertekek: Optional[Sequence[float]] = None, eredeti: str = "",
                  szarmaztatott_suly: float = SZARMAZTATOTT_SULY,
                  korrekcio_forras: str = "") -> List[Dict]:
    """Katalógus-segéd: a (vc_ref, T_ref) ajánlás pontja; ha korrekciós táblázat is van, további pontok:
        vc(T) = vc_ref · k(T) / k(T_ref)        (T_ref ≠ 15 min esetén is helyes)
    Az első pont címkéje „katalógus”, a származtatottaké „katalógus – származtatott” (jelölt feltevés); súlyuk 1
    (S43 MÓDOSÍTVA, 2026-11-27), a felhasználó átírhatja."""
    pontok = [pont({"vc": vc_ref, **egyeb}, T_ref, KATALOGUS, eredeti or f"vc {vc_ref:g} m/min @ {T_ref:g} min")]
    if korrekcio:
        k_ref = float(korrekcios_szorzo(T_ref, korrekcio))
        for T in (T_ertekek if T_ertekek is not None else sorted(korrekcio)):
            if abs(T - T_ref) < 1e-9:
                continue
            k = float(korrekcios_szorzo(T, korrekcio))
            vc = vc_ref * k / k_ref
            pontok.append(pont({"vc": vc, **egyeb}, T, SZARMAZTATOTT,
                               f"{vc_ref:g} × {k:.3f}/{k_ref:.3f} @ {T:g} min".replace(".", ","),
                               suly=szarmaztatott_suly,
                               megjegyzes=f"SZÁRMAZTATOTT – feltevés: {korrekcio_forras or 'éltartam-korrekciós táblázat'}"))
    return pontok


# ---------------------------------------------------------------------- ellenőrzés
def hasznalt(tabla: pd.DataFrame) -> pd.DataFrame:
    if "hasznal" not in tabla:
        return tabla
    return tabla[tabla["hasznal"].astype(bool)]


def kitolt(tabla: pd.DataFrame, valtozok: Sequence[str], geometria: Dict) -> (pd.DataFrame, List[str]):
    """A hiányzó éltartam-változót (pl. ap) a feladat geometriájából tölti, jelölve."""
    t = tabla.copy()
    uzenet = []
    for k in valtozok:
        if k not in t.columns:
            t[k] = np.nan
        hiany = t[k].isna()
        if hiany.any() and geometria.get(k) is not None:
            t.loc[hiany, k] = geometria[k]
            uzenet.append(f"{int(hiany.sum())} pontnál a(z) {k} hiányzott – a feladat értékével ({geometria[k]:g}) töltve."
                          .replace(".", ","))
    return t, uzenet


def ellenoriz(tabla: pd.DataFrame, valtozok: Sequence[str]) -> List[str]:
    """Adatellenőrzés: pozitív értékek, hiányzó adat, ismétlések (azonos beállítás – NEM átlagoljuk, ISO 3685 F.2)."""
    t = hasznalt(tabla)
    hibak = []
    if len(t) == 0:
        return ["Nincs használt pont."]
    for k in list(valtozok) + ["T"]:
        if k not in t or t[k].isna().any():
            hibak.append(f"Hiányzó érték a(z) „{k}” oszlopban.")
        elif (pd.to_numeric(t[k]) <= 0).any():
            hibak.append(f"Nem pozitív érték a(z) „{k}” oszlopban – minden mennyiség pozitív kell legyen.")
    if "suly" in t and t["suly"].notna().any():
        s = pd.to_numeric(t["suly"]).fillna(1.0)
        if (s < 0).any():
            hibak.append("Negatív súly a ponttáblában – a súly 0 (a pont nem számít) vagy pozitív lehet.")
        elif (s <= 0).all():
            hibak.append("Minden pont súlya 0 – legalább egy pont súlya legyen pozitív (vagy töröld a súlyokat).")
    if not hibak:
        kulcs = t[list(valtozok)].round(9).astype(str).agg("|".join, axis=1)
        ism = kulcs.duplicated(keep=False)
        if ism.any():
            hibak.append(f"{int(ism.sum())} pont azonos beállítású (ismétlés) – nem átlagoljuk; a szórásuk a mérés "
                         "tiszta hibáját mutatja.")
    return hibak


def azonosithatosag(tabla: pd.DataFrame, valtozok: Sequence[str], tures: float = 1e-6):
    """Mely változó hatása becsülhető a pontokból. Az állandó (nem változó) oszlop nem lehet modellváltozó: értéke
    rögzül. Visszaad: (azonosítható változók, {állandó változó: érték}, üzenetek)."""
    t = hasznalt(tabla)
    jo, allando, uzenet = [], {}, []
    for k in valtozok:
        x = np.log(pd.to_numeric(t[k]).to_numpy(dtype=float))
        if len(x) and np.ptp(x) > tures:
            jo.append(k)
        elif len(x):
            allando[k] = float(np.exp(x[0]))
    return jo, allando, uzenet
