"""Közös réteg: adatszerkezetek, célfüggvények és a korlátok összegzése (folyamattól független).

Célfüggvények (Horváth–Somló 1979, 1.2. fejezet):
    darabköltség   K   = K_M·(t_L + t_mell) + (K_M·t_cs + K_S)·t_L/T
    darabidő       t_d = t_L + t_mell + t_cs·t_L/T
A főidőt (t_L), a technológiai jellemzőket és a folyamatfüggő korlátokat a folyamatmodul adja
(forgacs_opt.folyamatmodul; egyetlen megvalósítás: külső hosszesztergálás), az éltartamot (T) és az
érvényességi tartományt a szerszám éltartam-modellje.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np

from .folyamatmodul import ALAPERTELMEZETT, Folyamatmodul
from .modellek import (TaylorModell, KienzleModell, HatvanyEroModell,
                       GeometriaiRa, IllesztettRa)

EroModell = Union[KienzleModell, HatvanyEroModell]
RaModell = Union[GeometriaiRa, IllesztettRa]


@dataclass
class Gep:
    P_max: float                    # kW, főhajtás
    n_min: float                    # 1/min
    n_max: float                    # 1/min
    eta: float = 0.8                # hatásfok
    f_min: float = 0.01             # mm/ford, a gép fordulatonkénti munkaelőtolás-tartománya (nem a gyorsjárat)
    f_max: float = 10.0
    F_max: Optional[float] = None   # N, szerszám/befogás
    M_max: Optional[float] = None   # Nm
    vf_max: Optional[float] = None  # mm/min, legnagyobb munkaelőtolási sebesség (v_f = f·n), CNC-gépeknél


@dataclass
class Gazdasagi:
    K_M: float      # Ft/min  gép + kezelő
    K_S: float      # Ft/él   egy szerszámél költsége
    t_cs: float     # min     szerszámcsere-idő
    t_mell: float   # min/db  mellékidő


@dataclass
class ForgacstoresiAblak:
    """f_also·ap^k ≤ f ≤ f_felso·ap^k  (k = 0: a fogásmélységtől független ablak)."""
    f_also: Optional[float] = None
    f_felso: Optional[float] = None
    kitevo: float = 0.0


@dataclass
class Szerszam:
    """Egy anyag–lapka párosítás összes modellje. Az éltartam-modell bármely variáns lehet
    (eltartam(vc, f, ap), ervenyes(vc, f, ap), tartomany); a `taylor` név a régi kód kedvéért álnév."""
    eltartam: TaylorModell
    ero: Optional[EroModell] = None
    ra: Optional[RaModell] = None
    ablak: ForgacstoresiAblak = field(default_factory=ForgacstoresiAblak)
    nev: str = ""

    @property
    def taylor(self):
        return self.eltartam

    @taylor.setter
    def taylor(self, modell):
        self.eltartam = modell


@dataclass
class Feladat:
    D: float                         # mm, a fogás átmérője
    L: float                         # mm, megmunkált hossz
    ap: float                        # mm
    Ra_max: Optional[float] = None   # µm
    tartomanyon_belul: bool = True   # csak a modell érvényességi tartományában keres
    T_min: Optional[float] = None    # min, legkisebb megengedett éltartam (gyakorlati korlát: ritkább élcsere)
    T_max: Optional[float] = None    # min, legnagyobb éltartam (T_min = T_max: rögzített éltartam, szemléltetéshez)
    LD_max: Optional[float] = None   # megengedett karcsúság L/D (a fogás utáni átmérővel); tokmány ~3
    burok: Optional[bool] = None     # a mérési pontok konvex burka korlát-e; None = a modell alapértéke
                                     # (kiterjesztett Taylor: csak jelzés; Colding: keresési tér)
    burok_margo: float = 0.0         # relatív log-margó a burok körül (0,1 = 10%); a jelzés mindig a margó nélküli burok


def celfuggvenyek(t_L, T, gazd: Gazdasagi):
    """(K, t_d) a főidőből és az éltartamból."""
    K = gazd.K_M * (t_L + gazd.t_mell) + (gazd.K_M * gazd.t_cs + gazd.K_S) * t_L / T
    t_d = t_L + gazd.t_mell + gazd.t_cs * t_L / T
    return K, t_d


def ertekel(vc, f, feladat: Feladat, szerszam: Szerszam, gep: Gep, gazd: Gazdasagi,
            folyamat: Optional[Folyamatmodul] = None):
    """Vektorizált kiértékelés. Visszaad egy szótárat a jellemzőkkel,
    a korlátonkénti kihasználtsággal (≤ 1 megengedett), az 'ok' maszkkal és a korlátsértés mértékével."""
    modul = folyamat or ALAPERTELMEZETT
    vc = np.asarray(vc, dtype=float)
    f = np.asarray(f, dtype=float)

    jell = modul.jellemzok(vc, f, feladat, szerszam, gep)
    T = szerszam.eltartam.eltartam(vc, f, feladat.ap)
    K, t_d = celfuggvenyek(jell["t_L"], T, gazd)
    ki = {"vc": vc, "f": f, "n": jell["n"], "T": T, "t_L": jell["t_L"], "K": K, "t_d": t_d}
    ki.update({k: v for k, v in jell.items() if k not in ki})
    if hasattr(szerszam.eltartam, "he"):          # he-alapú éltartam-modell (Colding): a he is kimenet
        ki["he"] = szerszam.eltartam.he(f, feladat.ap) + 0.0 * vc

    kh = modul.korlatok(jell, vc, f, feladat, szerszam, gep)   # kihasználtságok: érték / határ, ≤ 1 a megengedett
    if feladat.T_min is not None:
        kh["T_min"] = feladat.T_min / T
    if feladat.T_max is not None:
        kh["T_max"] = T / feladat.T_max
    d = burok_tavolsag(vc, f, feladat, szerszam)
    if d is not None:
        ki["burok_tav"] = d
        if feladat.tartomanyon_belul and burok_korlat(feladat, szerszam):
            # kihasználtság: 1 + (log-távolság a margóval kitolt buroktól) – kívül folytonosan nő (GA, Deb-szabályok)
            kh["burok"] = 1.0 + d - np.log1p(feladat.burok_margo)

    ok = np.ones(np.broadcast(vc, f).shape, dtype=bool)
    sertes = np.zeros(ok.shape)   # korlátsértés mértéke: Σ max(0, kihasználtság − 1)
    for v in kh.values():
        ok &= v <= 1.0 + 1e-9
        sertes += np.maximum(0.0, v - 1.0 - 1e-9)
    if feladat.tartomanyon_belul:
        bent = szerszam.eltartam.ervenyes(vc, f, feladat.ap)
        ok &= bent
        sertes += np.where(bent, 0.0, 1.0)

    ki["kihasznaltsag"] = kh
    ki["ok"] = ok
    ki["sertes"] = sertes
    return ki


BUROKON_KIVUL = "burkon kívül – extrapolált (a mérési pontok log-térbeli konvex burka)"


def burok_tavolsag(vc, f, feladat: Feladat, szerszam: Szerszam):
    """Előjeles log-távolság a mérési pontok konvex burkától (≤ 0: belül); None, ha a modellnek nincs burka."""
    fv = getattr(szerszam.eltartam, "burok_tavolsag", None)
    d = fv(vc, f, feladat.ap) if fv is not None else None
    return None if d is None else d + 0.0 * np.asarray(vc, dtype=float) * np.asarray(f, dtype=float)


def burok_korlat(feladat: Feladat, szerszam: Szerszam) -> bool:
    """A burok keresési korlát-e ebben a feladatban (a Feladat.burok felülírja a modell alapértékét)."""
    if getattr(szerszam.eltartam, "burok", None) is None:
        return False
    return feladat.burok if feladat.burok is not None else bool(getattr(szerszam.eltartam, "burok_korlat", False))


def burkon_belul(vc, f, feladat: Feladat, szerszam: Szerszam) -> Optional[bool]:
    """A pont a (margó nélküli) burkon belül van-e; None, ha nincs burok."""
    d = burok_tavolsag(vc, f, feladat, szerszam)
    return None if d is None else bool(float(d) <= 1e-9)


def aktiv_korlatok(kihasznaltsag: dict, tures: float = 0.01):
    """Azok a korlátok, amelyek az adott pontban (közel) határon vannak."""
    return [nev for nev, v in kihasznaltsag.items() if float(v) >= 1.0 - tures]


def keresesi_hatarok(feladat: Feladat, szerszam: Szerszam, gep: Gep, folyamat: Optional[Folyamatmodul] = None):
    """A döntési változók keresési határai (a folyamatmodultól); esztergálásnál (vc_lo, vc_hi, f_lo, f_hi)."""
    return (folyamat or ALAPERTELMEZETT).keresesi_hatarok(feladat, szerszam, gep)


def pont_eredmeny(vc, f, feladat: Feladat, szerszam: Szerszam, gep: Gep, gazd: Gazdasagi, cel: str) -> dict:
    """Az optimalizálók közös kimenete egy (vc, f) pontra: jellemzők, kihasználtságok,
    aktív korlátok és az, hogy a pont az érvényességi tartomány határán van-e."""
    e = ertekel(vc, f, feladat, szerszam, gep, gazd)
    eredmeny = {k: float(v) for k, v in e.items() if k not in ("kihasznaltsag", "ok", "sertes", "modelltipus")}
    eredmeny["kihasznaltsag"] = {k: float(v) for k, v in e["kihasznaltsag"].items()}
    eredmeny["aktiv_korlatok"] = aktiv_korlatok(eredmeny["kihasznaltsag"])
    eredmeny["tartomany_hataran"] = szerszam.eltartam.hataron(vc, f, feladat.ap)
    eredmeny["burkon_belul"] = burkon_belul(vc, f, feladat, szerszam)
    if eredmeny["burkon_belul"] is False:
        eredmeny["tartomany_hataran"].append(BUROKON_KIVUL)
    eredmeny["burok_korlat"] = burok_korlat(feladat, szerszam)
    eredmeny["modelltipus"] = getattr(szerszam.eltartam, "tipus", "")
    eredmeny["cel"] = cel
    return eredmeny
