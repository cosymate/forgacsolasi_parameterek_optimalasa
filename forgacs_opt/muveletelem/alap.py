"""A műveletelemek közös interfésze és adatszerkezetei (D-terv D.3).

Egy műveletelem a megmunkálás egy lépése (pl. külső hosszesztergálás, fúrás, homlokmarás). A program a műveletelemtől
csak ennyit kér: a döntési változókat, a főidőt, a technológiai jellemzőket és a korlátokat. A célfüggvények (a
műveletelemre eső költség és idő), az éltartam-modell és az optimálók közösek – így a program a műveletelemtől
független, új műveletelem egy osztállyal felvehető.

Változók: szótárak (név → tömb), egymással broadcastolható alakban; minden függvény vektorizált.
Mértékegységek: vc m/min, f mm/ford, fz mm/fog, ap/ae/D/L mm, n 1/min, v_f mm/min, F N, P kW, M Nm, Ra µm, t min.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Valtozo:
    """Döntési változó (az optimálás ezeket keresi, log-skálán)."""
    nev: str
    cimke: str
    egyseg: str


@dataclass(frozen=True)
class Mezo:
    """A felületen bekérendő geometriai / feladatadat."""
    nev: str
    cimke: str
    egyseg: str
    alap: Optional[float] = None
    sugo: str = ""
    kotelezo: bool = True


@dataclass
class Szerszamadat:
    """A szerszám adatai – csak ami az adott műveletelemhez kell; a hiányzó adathoz tartozó korlát kimarad
    (figyelmeztetéssel). A Kienzle-állandók PÁRBAN, egy forrásból (kc1 / kc1.1 és mc – a gyártók eltérő párokat adnak)."""
    r_eps: Optional[float] = None          # mm, csúcssugár (esztergálás: Ra, he)
    kappa_r: float = 95.0                  # fok, főél-elhelyezési szög (fúrásnál a csúcsszög fele)
    z: Optional[int] = None                # élszám (marás)
    kc11: Optional[float] = None           # N/mm², fajlagos forgácsolóerő h = 1 mm-nél (Sandvik kc1, Seco kc1.1)
    mc: Optional[float] = None             # Kienzle-kitevő
    gamma: float = 0.0                     # fok, effektív homlokszög (korrekció: 1 − 0,01·(γ − γ_ref))
    gamma_ref: float = 0.0                 # fok, amelyre kc11 érvényes (Sandvik: 0°)
    ra_modell: str = "geometriai"          # "geometriai" (f²/(32 rε)) | "seco" (f²·50/rε, durva becslés) | "nincs"
    ap_min: Optional[float] = None         # lapka-ablak (forgácstörő): ap, mm
    ap_max: Optional[float] = None
    f_min: Optional[float] = None          # lapka-ablak: f (esztergálás, fúrás) ill. fz (marás)
    f_max: Optional[float] = None
    vc_min: Optional[float] = None         # gyártói vc-ablak (pl. fúró) – keresési határ
    vc_max: Optional[float] = None
    ablak_forras: str = ""                 # a lapka-/vc-ablak forrása (kiírásra)

    def homlokszog_tenyezo(self) -> float:
        return 1.0 - 0.01 * (self.gamma - self.gamma_ref)


@dataclass
class Korlatadat:
    """A feladat technológiai előírásai (opcionálisak)."""
    Ra_max: Optional[float] = None         # µm
    T_min: Optional[float] = None          # min, legkisebb éltartam (gyakorlati korlát)
    T_max: Optional[float] = None
    LD_max: Optional[float] = None         # karcsúság (esztergálás, a kész átmérővel)


def kc(sz: Szerszamadat, h):
    """Kienzle: kc = kc11 · h^(−mc) · Kγ (N/mm²); h a (közepes) forgácsvastagság, mm."""
    return sz.kc11 * np.power(h, -sz.mc) * sz.homlokszog_tenyezo()


class Muveletelem:
    """A műveletelemek alaposztálya. A leszármazott megadja: kod, nev, valtozok, geometria_mezok, eltartam_valtozok,
    foido(), jellemzok(), korlatok(), keresesi_hatarok()."""
    kod: str = ""
    nev: str = ""
    valtozok: Tuple[Valtozo, ...] = ()
    geometria_mezok: Tuple[Mezo, ...] = ()
    eltartam_valtozok: Tuple[str, ...] = ()        # mely mennyiségek szerepelhetnek az éltartam-összefüggésben
    szerszam_mezok: Tuple[str, ...] = ()           # a Szerszamadat mely mezői értelmezettek (felület)

    # ------------------------------------------------------------------ kötelező
    def foido(self, x: Dict, g: Dict):
        raise NotImplementedError

    def jellemzok(self, x: Dict, g: Dict, sz: Szerszamadat, gep) -> Dict:
        raise NotImplementedError

    def korlatok(self, jell: Dict, x: Dict, g: Dict, sz: Szerszamadat, gep, korl: Korlatadat) -> Dict:
        raise NotImplementedError

    def keresesi_hatarok(self, g: Dict, sz: Szerszamadat, gep) -> Dict[str, Tuple[float, float]]:
        raise NotImplementedError

    # ------------------------------------------------------------------ közös
    def geometria(self, g: Dict) -> Dict:
        """A geometria kiegészítve az alapértékekkel; hiányzó kötelező mező → ValueError."""
        ki = dict(g)
        for m in self.geometria_mezok:
            if ki.get(m.nev) is None:
                if m.alap is not None:
                    ki[m.nev] = m.alap
                elif m.kotelezo:
                    raise ValueError(f"{self.nev}: hiányzó adat – {m.cimke} ({m.nev}).")
        return ki

    def eltartam_bemenet(self, x: Dict, g: Dict, sz: Optional[Szerszamadat] = None) -> Dict:
        """Az éltartam-modell bemenete: a döntési változók + a geometriából az éltartam-változók (pl. ap)."""
        v = {k: g[k] for k in self.eltartam_valtozok if k in g and g[k] is not None}
        v.update(x)
        return v

    def log_konvex_korlatok(self, sz: Szerszamadat) -> bool:
        """Minden korlát monom-e a döntési változókban (→ log-változókban affin; az egzakt megoldó feltétele)."""
        return True

    def _gep_korlatok(self, n, gep, kh):
        kh["n_max"] = n / gep.n_max
        kh["n_min"] = gep.n_min / n
        return kh


def ablak_korlat(kh: Dict, ertek, also, felso, nev: str):
    """Ablak-korlát (pl. lapka f-ablaka) kihasználtságként: érték/felső ≤ 1 és alsó/érték ≤ 1."""
    if felso is not None:
        kh[f"{nev}_max"] = ertek / felso
    if also is not None:
        kh[f"{nev}_min"] = also / ertek
    return kh


def alak(x: Dict):
    return np.broadcast(*[np.asarray(v, dtype=float) for v in x.values()]).shape
