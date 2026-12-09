"""Általános (egyéni) műveletelem: a felhasználó a döntési változókat, a főidőt és a korlátokat képletként adja meg
(E-terv E.5; R-terv, konzultáció 2026-10-27: a program FŐ útja – a beépített műveletek csak SABLONOK, lásd `sablonok.py`):

    döntési változók x (név, egység, tartomány) · főidő t_g(x) · éltartam T(x) · korlátok  min ≤ g_i(x) ≤ max

Geometria (feladatleíró) – ÁLTALÁNOS ALAK:
    "valtozok":          [{"nev": "vc", "egyseg": "m/min", "min": 100, "max": 400}, …]   (legalább 1; V-2: 3-ig ellenőrzött)
    "segedmennyisegek":  [{"nev": "D", "egyseg": "mm", "ertek": 60, "eltartam": false},             (állandó)
                          {"nev": "n", "egyseg": "1/min", "keplet": "1000*vc/(pi*D)"}, …]         (származtatott)
                          – a képletekben névvel használhatók; az állandónál „eltartam”: true → az éltartam-összefüggésben
                          is szerepelhet (pl. ap); a származtatott a korábban megadott nevekből számolódik. A „he” nevű
                          származtatott mennyiség az egyenértékű forgácsvastagság: ha megvan, a Colding-modell is jelölt.
    "foido_keplet":      "pi*D*L/(1000*vc*f)"                                             (min)
    "korlat_kepletek":   [{"nev": "fordulatszám", "keplet": "1000*vc/(pi*D)", "max": 4000},
                          {"nev": "lapka f", "keplet": "f", "min": 0.12, "max": 0.6}, …]  (opcionális; min és/vagy max)
A képletek a biztonságos értelmezőn (kepletertelmezo) mennek át – nincs eval. Ha a főidő és minden felső korlát posinom,
minden alsó korlát monom a döntési változókban, a feladat log-konvex → az egzakt megoldó is fut.

RÉGI ALAK (visszafelé kompatibilis, ha nincs „valtozok”): vc és f döntési változó, vc_min … f_max a geometriában,
p1–p3 szabad paraméterek, d_n átmérő a fordulatszám-korláthoz. Példa: t_g = pi * p1 * p2 / (1000 * vc * f).
"""
from __future__ import annotations

import keyword
import re
from typing import Dict, Optional

import numpy as np

from ..kepletertelmezo import ALLANDOK, FUGGVENYEK, Keplet, KepletHiba
from .alap import Mezo, Muveletelem, Valtozo

_NEV = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
HE = "he"                                   # a Colding-modell egyenértékű forgácsvastagságának fenntartott neve


# a ponttábla saját oszlopai és az éltartam jele: változó vagy segédmennyiség nem viselheti ezeket a neveket (a pontok
# az éltartamot „T” kulcs alatt tárolják – egy „T” nevű változó felülírná) [hibakeresés, 2026-11-10]
FOGLALT_NEVEK = {"T": "az éltartam jele", "N": "a darab/él adat jele", "eltartam": "a ponttábla oszlopa",
                 "forras": "a ponttábla oszlopa", "suly": "a ponttábla oszlopa", "eredeti": "a ponttábla oszlopa",
                 "megjegyzes": "a ponttábla oszlopa", "hasznal": "a ponttábla oszlopa", "id": "a ponttábla oszlopa"}


def _nev_ellenoriz(nev: str, mi: str):
    if not nev or not _NEV.match(nev):
        raise ValueError(f"Érvénytelen {mi}-név: „{nev}” (ékezet nélküli betűvel kezdődjön; csak ékezet nélküli betű, "
                         "szám és aláhúzás lehet benne).")
    if nev in FUGGVENYEK or nev in ALLANDOK:
        raise ValueError(f"A(z) „{nev}” foglalt név (függvény vagy állandó) – válassz másikat.")
    if keyword.iskeyword(nev):
        raise ValueError(f"A(z) „{nev}” a képletek nyelvének foglalt szava – válassz másik {mi}-nevet.")
    if nev in FOGLALT_NEVEK:
        raise ValueError(f"A(z) „{nev}” foglalt név ({FOGLALT_NEVEK[nev]}) – válassz másik {mi}-nevet.")


def szarmaztatott(s: Dict) -> bool:
    """Képlettel megadott (a döntési változóktól függő) segédmennyiség-e."""
    return bool(s.get("keplet")) and s.get("ertek") is None


class Egyeni(Muveletelem):
    kod = "egyeni"
    nev = "általános művelet (saját főidő-képlet)"
    valtozok = (Valtozo("vc", "Vágósebesség vc", "m/min"), Valtozo("f", "Előtolás f", "mm/ford vagy mm/fog"))
    geometria_mezok = (
        Mezo("vc_min", "Legkisebb vc", "m/min"), Mezo("vc_max", "Legnagyobb vc", "m/min"),
        Mezo("f_min", "Legkisebb f", "mm/ford vagy mm/fog"), Mezo("f_max", "Legnagyobb f", "mm/ford vagy mm/fog"),
        Mezo("p1", "Paraméter p1", "–", None, "A főidő-képletben használható szám (pl. átmérő).", kotelezo=False),
        Mezo("p2", "Paraméter p2", "–", None, "", kotelezo=False),
        Mezo("p3", "Paraméter p3", "–", None, "", kotelezo=False),
        Mezo("d_n", "Átmérő a fordulatszámhoz d_n", "mm", None,
             "Ha megadja, a gép n-korlátja is érvényesül: n = 1000·vc/(π·d_n).", kotelezo=False),
    )
    eltartam_valtozok = ("vc", "f")

    def __init__(self, g: Optional[Dict] = None):
        self.altalanos = bool(g and g.get("valtozok"))
        self._szarm = ()
        self._seged = ()
        if not self.altalanos:
            return
        vv = g["valtozok"]
        # V-2 (2026-11-19): felső korlát nincs (a korábbi 1–3 dokumentált indok nélkül került be – S55 [ELAVULT]); a tesztelt
        # változószám fölött figyelmeztetés (optimum.N_TESZTELT, a feladatleíró és a kimenet írja ki)
        if len(vv) < 1:
            raise ValueError("Az általános műveletnek legalább egy döntési változója kell.")
        sg = g.get("segedmennyisegek") or []
        nevek = [v["nev"] for v in vv] + [s["nev"] for s in sg]
        for v in vv:
            _nev_ellenoriz(v["nev"], "változó")
        for s in sg:
            _nev_ellenoriz(s["nev"], "segédmennyiség")
        if len(set(nevek)) != len(nevek):
            raise ValueError("A döntési változók és a segédmennyiségek nevei legyenek különbözők.")
        self.valtozok = tuple(Valtozo(v["nev"], v.get("cimke") or v["nev"], v.get("egyseg") or "–") for v in vv)
        allandok = [s for s in sg if not szarmaztatott(s)]
        self._seged = tuple(s["nev"] for s in allandok)
        # származtatott mennyiségek a megadás sorrendjében: csak a változókra, az állandókra és a korábbiakra hivatkozhatnak
        ismert = [v.nev for v in self.valtozok] + list(self._seged)
        szarm = []
        for s in sg:
            if szarmaztatott(s):
                try:
                    k = Keplet(s["keplet"], tuple(ismert))
                except KepletHiba as hiba:
                    raise KepletHiba(f"A(z) „{s['nev']}” segédmennyiség képlete: {hiba}") from None
                szarm.append((s["nev"], k))
                ismert.append(s["nev"])
        self._szarm = tuple(szarm)
        self.eltartam_valtozok = tuple(v["nev"] for v in vv) + tuple(s["nev"] for s in allandok if s.get("eltartam"))
        self.geometria_mezok = ()
        self._foido_szoveg = g.get("foido_keplet")              # a log-konvexitás vizsgálatához
        self._korlatok_szoveg = list(g.get("korlat_kepletek") or [])

    # ------------------------------------------------------------------ közös
    def _nevek(self):
        if not self.altalanos:
            return ("vc", "f", "p1", "p2", "p3")
        return tuple(v.nev for v in self.valtozok) + self._seged + tuple(n for n, _ in self._szarm)

    def _keplet(self, g):
        szoveg = g.get("foido_keplet")
        if not szoveg:
            raise ValueError("Általános művelet: a főidő-képlet hiányzik.")
        k = Keplet(szoveg, self._nevek())
        if not self.altalanos:
            hiany = [p for p in ("p1", "p2", "p3") if p in k.hasznalt and g.get(p) is None]
            if hiany:
                raise KepletHiba(f"A főidő-képlet a(z) {', '.join(hiany)} paramétert használja, de nincs megadva.")
        return k

    def _korlat_kepletek(self, g):
        return [(i, s, Keplet(s["keplet"], self._nevek())) for i, s in enumerate(g.get("korlat_kepletek") or [], 1)]

    def geometria(self, g):
        if not self.altalanos:
            ki = super().geometria(g)
            self._keplet(ki)          # korai ellenőrzés
            return ki
        ki = dict(g)
        for s in g.get("segedmennyisegek") or []:
            if szarmaztatott(s):
                continue
            if s.get("ertek") is None:
                raise ValueError(f"Általános művelet: a(z) „{s['nev']}” segédmennyiség értéke (vagy képlete) hiányzik.")
            ki.setdefault(s["nev"], float(s["ertek"]))      # egy pont saját értéke (pl. ap) elsőbbséget kap
        for v in g["valtozok"]:
            lo, hi = v.get("min"), v.get("max")
            if lo is None or hi is None or not 0 < lo < hi:
                raise ValueError(f"Általános művelet: a(z) „{v['nev']}” tartománya érvénytelen (0 < min < max kell).")
        self._keplet(ki)
        for _, s, _k in self._korlat_kepletek(ki):
            mx, mn = s.get("max"), s.get("min")
            nev = s.get("nev") or s["keplet"]
            if (mx is None or mx <= 0) and (mn is None or mn <= 0):
                raise ValueError(f"Általános művelet: a(z) „{nev}” korlát határa hiányzik "
                                 "(legalább a legkisebb vagy a legnagyobb érték kell, pozitív számmal).")
            if mx is not None and mn is not None and mn > mx:
                raise ValueError(f"Általános művelet: a(z) „{nev}” korlát legkisebb értéke nagyobb a legnagyobbnál.")
        self._foido_ellenorzes(ki)
        return ki

    def _foido_ellenorzes(self, g):
        """A főidő a döntési változók tartományában mindenütt pozitív és véges legyen (különben a költség negatív vagy a
        számítás nullával oszt) – a tartomány sarkain, közepén és véletlen mintákon ellenőrizve."""
        rng = np.random.default_rng(0)
        lo = np.log([float(v["min"]) for v in g["valtozok"]])
        hi = np.log([float(v["max"]) for v in g["valtozok"]])
        L = rng.uniform(lo, hi, (64, len(lo)))
        sarok = np.array(np.meshgrid(*[[a, b] for a, b in zip(lo, hi)])).reshape(len(lo), -1).T
        L = np.vstack([L, sarok, (lo + hi) / 2])
        x = {v["nev"]: np.exp(L[:, i]) for i, v in enumerate(g["valtozok"])}
        with np.errstate(all="ignore"):
            t = np.broadcast_to(np.asarray(self.foido(x, g), float), (len(L),))
        rossz = ~(np.isfinite(t) & (t > 0))
        if rossz.any():
            i = int(np.argmax(rossz))
            hol = ", ".join(f"{k} = {x[k][i]:.4g}" for k in x).replace(".", ",")
            ertek = "nem értelmezett" if not np.isfinite(t[i]) else f"{t[i]:.4g} min".replace(".", ",")
            raise ValueError(f"Általános művelet: a főidő-képlet a döntési változók tartományában nem mindenütt pozitív "
                             f"(pl. {hol} mellett t_g = {ertek}) – ellenőrizd a képletet és a tartományokat.")

    def _ertekek(self, x, g):
        if not self.altalanos:
            return {"vc": x["vc"], "f": x["f"], **{p: g[p] for p in ("p1", "p2", "p3") if g.get(p) is not None}}
        ert = {**{k: g[k] for k in self._seged}, **{v.nev: x[v.nev] for v in self.valtozok}}
        with np.errstate(all="ignore"):
            for nev, k in self._szarm:
                ert[nev] = k(**{n: ert[n] for n in k.hasznalt})
        return ert

    def foido(self, x, g):
        k = self._keplet(g)
        ert = self._ertekek(x, g)
        return k(**{n: ert[n] for n in k.hasznalt}) if self.altalanos else k(**ert)

    def jellemzok(self, x, g, sz, gep):
        j = {"t_g": self.foido(x, g)}
        if not self.altalanos and g.get("d_n"):
            j["n"] = 1000.0 * np.asarray(x["vc"], float) / (np.pi * g["d_n"])
        if self.altalanos:
            ert = self._ertekek(x, g)
            for nev, _k in self._szarm:                # a származtatott mennyiségek is a kimenet részei (pl. n, Pc)
                j.setdefault(nev, ert[nev])
            for i, s, k in self._korlat_kepletek(g):
                j[f"keplet_{i}"] = k(**{n: ert[n] for n in k.hasznalt})
        return j

    def korlatok(self, jell, x, g, sz, gep, korl):
        kh = {}
        if not self.altalanos and "n" in jell:
            self._gep_korlatok(jell["n"], gep, kh)
        if self.altalanos:
            with np.errstate(all="ignore"):
                for i, s, _k in self._korlat_kepletek(g):
                    if s.get("max") is not None:
                        kh[f"keplet_{i}"] = jell[f"keplet_{i}"] / float(s["max"])
                    if s.get("min") is not None:
                        kh[f"keplet_{i}_min"] = float(s["min"]) / jell[f"keplet_{i}"]
        return kh

    def korlat_nevek(self, g) -> Dict[str, str]:
        """A képletes korlátok megjelenítendő neve (kimenet: „aktív korlátok”)."""
        ki = {}
        for i, s in enumerate(g.get("korlat_kepletek") or [], 1):
            nev = s.get("nev") or s["keplet"]
            ki[f"keplet_{i}"] = nev + (" (legnagyobb)" if s.get("min") is not None else "")
            ki[f"keplet_{i}_min"] = nev + " (legkisebb)"
        return ki

    def keresesi_hatarok(self, g, sz, gep):
        if self.altalanos:
            return {v["nev"]: (float(v["min"]), float(v["max"])) for v in g["valtozok"]}
        return {"vc": (g["vc_min"], g["vc_max"]), "f": (g["f_min"], g["f_max"])}

    # ------------------------------------------------------------------ Colding (egyenértékű forgácsvastagság)
    def van_he(self) -> bool:
        return any(n == HE for n, _ in self._szarm)

    def he_fuggesei(self) -> set:
        """Mely döntési változóktól függ a he (közvetve is) – az optimálásnál ezek „használt” változók."""
        if not self.van_he():
            return set()
        fugg = {}
        for nev, k in self._szarm:
            s = set()
            for h in k.hasznalt:
                s |= fugg.get(h, {h})
            fugg[nev] = s
        return {v.nev for v in self.valtozok} & fugg[HE]

    def eltartam_bemenet(self, x, g, sz=None):
        v = super().eltartam_bemenet(x, g, sz)
        if self.altalanos and self.van_he():
            v[HE] = self._ertekek(x, g)[HE]
        return v

    def he_pontokra(self, t, g, sz=None):
        """A ponttábla soraira a he (a pontok változóiból és a segédmennyiségekből); None, ha nincs he-képlet."""
        if not (self.altalanos and self.van_he()):
            return None
        x = {v.nev: t[v.nev].to_numpy(float) if v.nev in t else np.full(len(t), np.nan) for v in self.valtozok}
        gg = dict(g)
        for k in self._seged:
            if k in t:
                gg[k] = t[k].to_numpy(float)
        return np.asarray(self._ertekek(x, gg)[HE], dtype=float) * np.ones(len(t))

    # ------------------------------------------------------------------ egzakt megoldó feltétele
    def log_konvex_korlatok(self, sz):
        """Log-konvex-e (geometriai program): a főidő posinom, a felső korlátok posinomok, az alsók monomok."""
        if not self.altalanos:
            return False          # a régi alak főidő-képlete tetszőleges → az egzakt megoldó nem garantált
        valt = [v.nev for v in self.valtozok]
        kat = {}

        def feloldo(nev):
            if nev in kat:
                return kat[nev] or "egyeb"
            return None

        for nev, k in self._szarm:
            kat[nev] = k.kategoria(valt, feloldo)
        g = {"foido_keplet": self._foido_szoveg}
        try:
            if self._keplet(g).kategoria(valt, feloldo) not in ("allando", "monom", "posinom"):
                return False
            for _, s, k in self._korlat_kepletek({"korlat_kepletek": self._korlatok_szoveg}):
                c = k.kategoria(valt, feloldo)
                if s.get("max") is not None and c not in ("allando", "monom", "posinom"):
                    return False
                if s.get("min") is not None and c not in ("allando", "monom"):
                    return False
        except Exception:                    # hiányos / hibás képlet: az egzakt megoldó nem alkalmazható
            return False
        return True


# ---------------------------------------------------------------------- sablonok (E.5 / R-terv G8)
def sablon(kod: str, geometria: Optional[Dict] = None, gep: Optional[Dict] = None) -> Dict:
    """A beépített műveletelem az általános séma szerint kitöltve (szerkeszthető geometria-szótár) – a sablonkönyvtár
    (`forgacs_opt.sablonok`) főidő-sablonja, a gép legnagyobb fordulatszámával mint korlátképlettel."""
    from ..sablonok import feladat_sablon
    return feladat_sablon(kod, geometria, gep)
