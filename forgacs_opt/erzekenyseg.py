"""Érzékenységvizsgálat: mennyire függ az optimum attól, amit csak becsültünk.

Két elemzés:
    tornado()    – a feltételezett (sárga) bemenetek egyenkénti változtatása; minden változathoz újraoptimál, és megadja
                   a célfüggvény-optimum és a vc-optimum változását, valamint a VESZTESÉGET: mennyivel rosszabb az
                   alap-optimum a módosított modell szerint, mint a módosított modell saját optimuma (ha az alap-pont
                   egyáltalán megengedett marad). A veszteség a robusztusság mértéke: „ha a feltételezés téves,
                   mennyit veszítünk azzal, hogy az alap-optimumot használjuk”.
    bootstrap()  – a Taylor-állandók bizonytalansága: a mérési pontok visszatevéses újramintavételezése, újraillesztés
                   (log-lineáris regresszió), újraoptimálás → az optimum (K, t_d, vc, f, T) eloszlása.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from .folyamat import Feladat, Gazdasagi, Gep, Szerszam, ertekel
from .modellek import GeometriaiRa, TaylorModell
from .racskereses import optimalizal as racs
from .illesztes import taylor_illesztes   # (újraexport: korábban itt volt definiálva)

CEL_ERTEK = {"K": "K", "t_d": "t_d"}


@dataclass
class SzorzottRa:
    """Egy érdességmodell kimenete egy szorzóval (pl. a geometriai becslés alulbecslésének korrekciójára)."""
    alap: object
    szorzo: float

    def ra(self, vc, f, ap):
        return self.szorzo * self.alap.ra(vc, f, ap)


@dataclass
class Valtozat:
    tenyezo: str          # a vizsgált feltételezés neve (a tornádóábra sora)
    szint: str            # pl. "−20 %", "+50 %", "0°", "×1,5"
    irany: int            # −1: csökkentve, +1: növelve (az ábra színe)
    nagy: bool            # a nagyobb változtatás (az ábrán körvonalas oszlop)
    modosit: Callable     # (szerszam, gazd) → (szerszam', gazd')


def _gazd(mezo, szorzo):
    return lambda sz, g: (sz, replace(g, **{mezo: getattr(g, mezo) * szorzo}))


def _cv(szorzo):
    def f(sz, g):
        uj = copy.deepcopy(sz)
        uj.eltartam = replace(sz.eltartam, Cv=sz.eltartam.Cv * szorzo)
        return uj, g
    return f


def _ero(**mezok):
    def f(sz, g):
        uj = copy.deepcopy(sz)
        uj.ero = replace(sz.ero, **mezok)
        return uj, g
    return f


def _ra(szorzo):
    def f(sz, g):
        uj = copy.deepcopy(sz)
        uj.ra = SzorzottRa(sz.ra, szorzo)
        return uj, g
    return f


def _szazalek(p):
    return f"{p:+.0f} %".replace("-", "−")


def valtozatok(szerszam: Szerszam) -> List[Valtozat]:
    """A vizsgált változatok egy szerszámmodellhez. Csak azt változtatjuk, ami feltételezés: gazdasági adatok;
    a katalógusos Kienzle-értékek homlokszög-korrekciója (γ) és a feltételezett κr; az éltartam abszolút szintje
    (Cv); a geometriai Ra-becslés (csak ha az Ra nem mérésből illesztett)."""
    v = []
    for mezo, nev in (("K_M", "K_M – gép + kezelő"), ("K_S", "K_S – lapkaár × árfolyam"),
                      ("t_cs", "t_cs – szerszámcsere-idő"), ("t_mell", "t_mell – mellékidő")):
        for p, nagy in ((-20, False), (20, False), (-50, True), (50, True)):
            v.append(Valtozat(nev, _szazalek(p), int(np.sign(p)), nagy, _gazd(mezo, 1 + p / 100)))
    for p, nagy in ((-20, False), (20, False)):
        v.append(Valtozat("Cv – éltartam szintje", _szazalek(p), int(np.sign(p)), nagy, _cv(1 + p / 100)))
    # „ToolGuide-szint”: a ToolGuide éltartama M01/M03-on kb. 3,5× rövidebb a mi modellünkénél → Cv·(1/3,5)^m
    v.append(Valtozat("Cv – éltartam szintje", "T/3,5 (ToolGuide)", -1, True, _cv((1 / 3.5) ** szerszam.eltartam.m)))
    ero = szerszam.ero
    # katalógusos Kienzle-értékek (γ_ref ≠ γ): a homlokszög és a κr feltételezés; mérésből illesztett erőmodellnél
    # (M04) a geometria a forrásból ismert, és az illesztés azzal készült → nem változtatjuk
    katalogus = ero is not None and getattr(ero, "gamma_ref_deg", None) is not None and ero.gamma_deg != ero.gamma_ref_deg
    if katalogus:
        for g, irany in ((ero.gamma_deg - 7, -1), (ero.gamma_deg + 7, 1)):
            v.append(Valtozat("γ – effektív homlokszög", f"{g:g}°", irany, False, _ero(gamma_deg=g)))
        for k, irany in ((ero.kappa_r_deg - 5, -1), (ero.kappa_r_deg + 5, 1)):
            v.append(Valtozat("κr – főél-elhelyezési szög", f"{k:g}°", irany, False, _ero(kappa_r_deg=k)))
    if isinstance(szerszam.ra, GeometriaiRa):
        for s, nagy in ((1.5, False), (2.0, True)):
            v.append(Valtozat("Ra-szorzó (geometriai becslés)", f"×{s:g}".replace(".", ","), 1, nagy, _ra(s)))
    return v


def eltartam_valtozat(nev: str, modell) -> Valtozat:
    """Az éltartam-modell cseréje (pl. kiterjesztett Taylor → Colding ugyanarra az adatsorra) – a modellválasztás
    hatása (B6). A többi modell (erő, Ra, forgácstörés) változatlan."""
    def f(sz, g):
        uj = copy.deepcopy(sz)
        uj.eltartam = modell
        return uj, g
    return Valtozat("éltartam-modell", nev, 1, True, f)


def empirikus_ra_valtozat(modell=None) -> Valtozat:
    """A geometriai Ra-becslés helyett empirikus Ra = C·f^b (alapból Gombár 2026, C45 – lásd modellek.HatvanyRa)."""
    from .modellek import HatvanyRa
    modell = modell or HatvanyRa()

    def f(sz, g):
        uj = copy.deepcopy(sz)
        uj.ra = modell
        return uj, g
    return Valtozat("Ra-modell", "empirikus C45 (Gombár)", 1, True, f)


def tornado(feladat: Feladat, szerszam: Szerszam, gep: Gep, gazd: Gazdasagi, cel: str = "K",
            optimalizalo: Callable = None, tovabbi: Optional[List[Valtozat]] = None) -> pd.DataFrame:
    """Egy eset (modell, feladat, célfüggvény) összes változata. Oszlopok: tényező, szint, irány, nagy,
    cel_opt, d_cel_%, d_vc_%, d_f_%, aktív korlátok, veszteseg_% (None, ha az alap-pont nem megengedett).
    tovabbi: kiegészítő változatok (pl. eltartam_valtozat, empirikus_ra_valtozat) – alapból nincs."""
    opt = optimalizalo or (lambda fe, sz, gp, gz, c: racs(fe, sz, gp, gz, cel=c))
    alap = opt(feladat, szerszam, gep, gazd, cel)
    if alap is None:
        raise ValueError("Az alapesetnek nincs megengedett megoldása.")
    sorok = []
    for v in valtozatok(szerszam) + list(tovabbi or []):
        sz, gz = v.modosit(szerszam, gazd)
        e = opt(feladat, sz, gep, gz, cel)
        sor = {"tenyezo": v.tenyezo, "szint": v.szint, "irany": v.irany, "nagy": v.nagy}
        if e is None:
            sor.update(megengedett=False)
        else:
            # az alap-optimum a módosított modell szerint
            a = ertekel(alap["vc"], alap["f"], feladat, sz, gep, gz)
            veszteseg = 100 * (float(a[cel]) / e[cel] - 1) if bool(a["ok"]) else None
            sor.update(megengedett=True, cel_opt=e[cel], vc=e["vc"], f=e["f"], T=e["T"],
                       d_cel_pct=100 * (e[cel] / alap[cel] - 1), d_vc_pct=100 * (e["vc"] / alap["vc"] - 1),
                       d_f_pct=100 * (e["f"] / alap["f"] - 1), aktiv=", ".join(e["aktiv_korlatok"]),
                       veszteseg_pct=veszteseg)
        sorok.append(sor)
    t = pd.DataFrame(sorok)
    t.attrs["alap"] = alap
    return t


# --------------------------------------------------------------------------
# Bootstrap a Taylor-állandókra
# --------------------------------------------------------------------------
def bootstrap(meresek: pd.DataFrame, feladat: Feladat, szerszam: Szerszam, gep: Gep, gazd: Gazdasagi,
              n: int = 200, seed: int = 0, celok=("K", "t_d")) -> pd.DataFrame:
    """meresek: vc_m_min, f_mm_ford, ap_mm, T_min oszlopokkal (a Kiserletek lap egy párosítása).
    Mintánként újraillesztés és újraoptimálás (az érvényességi tartomány és a mérési burok változatlan).
    Kiterjesztett Taylor: ln T-re OLS; Colding: ln T-re (illesztes.colding_illesztes), a nevező minden mérési pontban
    pozitív kell legyen. Visszaad mintánként és célfüggvényenként egy sort (az állandók – Taylor: Cv, m, yv, xv;
    Colding: c_K, c_H, c_M, c_N0, c_L –, cel, K, t_d, vc, f, T); a használhatatlan minták kimaradnak."""
    from .illesztes import colding_illesztes
    rng = np.random.default_rng(seed)
    d = meresek[["vc_m_min", "f_mm_ford", "ap_mm", "T_min"]].dropna().to_numpy(dtype=float)
    elt = szerszam.eltartam
    colding = getattr(elt, "tipus", "") == "colding"
    sorok = []
    for i in range(n):
        minta = d[rng.integers(0, len(d), len(d))]
        if colding:
            c = colding_illesztes(*minta.T, r_eps=elt.r_eps, kappa_r_deg=elt.kappa_r_deg)
            if c is None or not c["nevezo_pozitiv"]:
                continue
            # a nevező (N0 − L·ln he, ln he-ben lineáris) a TELJES keresett he-tartományban pozitív kell legyen, nem csak
            # a mintába került pontokban – különben a burok szélén (kis he) a jósolt éltartam elszáll
            he_hatar = [h for h in (elt.he_min, elt.he_max) if h is not None]
            if any(c["N0"] - c["L"] * np.log(h) <= 0 for h in he_hatar):
                continue
            allandok = {k: c[k] for k in ("K", "H", "M", "N0", "L")}
            oszlopok = {f"c_{k}": v for k, v in allandok.items()}
        else:
            illesztes = taylor_illesztes(*minta.T)
            if illesztes is None:
                continue
            allandok = oszlopok = dict(zip(("Cv", "m", "yv", "xv"), illesztes))
        sz = copy.deepcopy(szerszam)
        sz.eltartam = replace(elt, **allandok)
        for cel in celok:
            e = racs(feladat, sz, gep, gazd, cel=cel, pontok=200)
            if e is not None:
                sorok.append({"minta": i, **oszlopok, "cel": cel,
                              "K": e["K"], "t_d": e["t_d"], "vc": e["vc"], "f": e["f"], "T": e["T"]})
    return pd.DataFrame(sorok)
