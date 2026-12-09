"""Az éltartam-összefüggés egységes alakja (D-terv D.4): bármely bemeneti módból (család, szabad képlet, pontokból
épített modell) egy `EltartamModell` lesz, amelyet az optimáló műveletelemtől függetlenül használ.

Közös felület:
    lnT(v)            ln T (min) a változók szótárából (név → tömb)
    T(v)              exp(lnT)
    lnT_szoras(v)     ln T előrejelzési szórása (None, ha a modell nem ad bizonytalanságot)
    ervenyes(v)       a képlet értelmezett-e (véges, pozitív T; pl. Colding: N0 − L·ln he > 0)
    valtozok          a modell változói; doboz: {név: (min, max)} – az érvényességi doboz (lehet üres)
    burok             a pontok log-térbeli konvex burka (csak pontokból épített modellnél)
    log_konvex        ln T a változók logaritmusában affin (hatványfüggvény) → az egzakt megoldó használható
    loglin            (b0, {név: b_i}) ha log_konvex: ln T = b0 + Σ b_i·ln v_i
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ..kepletertelmezo import Keplet, KepletHiba


def fo_valtozo(dontesi: Sequence[str], kijelolt: Optional[str] = None) -> Tuple[Optional[str], str]:
    """D4 (CLAUDE.md „V-2 DÖNTÉS”, 2026-11-19; S58): a pontokból történő modellalkotás és az ellenőrzések „fő”, sebesség
    jellegű változója. Sorrend: a felhasználó által kijelölt döntési változó; különben a „vc” nevű, ha van; különben az
    ELSŐ döntési változó. A kitüntetett szerep indoka: az éltartamra a forgácsolási sebesség hat a legerősebben, és a
    szakaszos Taylor-összefüggés sebesség-résztartományokra bont (Horváth–Somló 1979, 28., 94. o.); a NÉV szerinti
    alapérték és az „első változó” tartalék SAJÁT (S58).
    Visszaad: (név vagy None, üzenet – üres, ha a fő változó a „vc”). ValueError, ha a kijelölt név nem döntési változó."""
    nevek = [n for n in dontesi if n]
    if kijelolt:
        if kijelolt not in nevek:
            raise ValueError(f"A kijelölt fő változó („{kijelolt}”) nem döntési változó (döntési változók: "
                             f"{', '.join(nevek) or '–'}).")
        nev, hogyan = kijelolt, "kijelölt fő változó"
    elif "vc" in nevek:
        return "vc", ""
    elif nevek:
        nev, hogyan = nevek[0], "az első döntési változó – a fő változó az 1. lépésben kijelölhető"
    else:
        return None, ""
    if nev == "vc":
        return nev, ""
    return nev, f"A szakaszos modell és az ellenőrzések a(z) {nev} változó mentén futnak ({hogyan})."


class EltartamModell:
    tipus = "általános"

    def __init__(self, valtozok: Tuple[str, ...], doboz: Optional[Dict] = None, leiras: str = "", forras: str = ""):
        self.valtozok = tuple(valtozok)
        self.doboz = dict(doboz or {})
        self.leiras = leiras
        self.forras = forras
        self.burok = None
        self.log_konvex = False
        self.loglin = None
        self.n_pont = 0

    def lnT(self, v: Dict):
        raise NotImplementedError

    def T(self, v: Dict):
        with np.errstate(over="ignore", invalid="ignore"):
            return np.exp(self.lnT(v))

    def lnT_szoras(self, v: Dict):
        return None

    def ervenyes(self, v: Dict):
        with np.errstate(all="ignore"):
            l = np.asarray(self.lnT(v), dtype=float)
        return np.isfinite(l)

    def dobozban(self, v: Dict):
        ok = True
        for k, (lo, hi) in self.doboz.items():
            if k in v:
                x = np.asarray(v[k], dtype=float)
                ok = ok & (x >= lo * (1 - 1e-9)) & (x <= hi * (1 + 1e-9))
        return ok

    def burok_tavolsag(self, v: Dict):
        """Előjeles log-távolság a pontok burkától (≤ 0 belül); None, ha nincs burok."""
        if self.burok is None:
            return None
        return self.burok.tavolsag(**{k: v[k] for k in self.burok.tengelyek})


class LoglinModell(EltartamModell):
    """ln T = b0 + Σ b_i·ln v_i (a Taylor-család általános alakja)."""
    tipus = "log-lineáris"

    def __init__(self, b0: float, egyutthatok: Dict[str, float], doboz=None, leiras="", forras=""):
        super().__init__(tuple(egyutthatok), doboz, leiras, forras)
        self.b0 = float(b0)
        self.b = {k: float(x) for k, x in egyutthatok.items()}
        self.log_konvex = True
        self.loglin = (self.b0, dict(self.b))

    def lnT(self, v):
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.b0 + sum(b * np.log(np.asarray(v[k], dtype=float)) for k, b in self.b.items())

    def taylor_alak(self):
        """(m, C, kitevők): vc·T^m·Π v_i^(y_i) = C, ha vc szerepel (m = −1/b_vc, y_i = b_i/b_vc, C = exp(−b0/b_vc))."""
        if "vc" not in self.b or self.b["vc"] >= 0:
            return None
        bv = self.b["vc"]
        return -1.0 / bv, float(np.exp(-self.b0 / bv)), {k: b / bv for k, b in self.b.items() if k != "vc"}


def kiterjesztett_taylor(Cv: float, m: float, yv: float = 0.0, xv: float = 0.0, doboz=None, forras="",
                         elotolas: str = "f") -> LoglinModell:
    """Kiterjesztett Taylor: T^m = Cv / (vc·f^yv·ap^xv)  ⇔  ln T = (ln Cv − ln vc − yv ln f − xv ln ap)/m.
    Az előtolás változója műveletelemenként más lehet (f vagy fz)."""
    if m <= 0:
        raise ValueError("A Taylor-kitevő (m) pozitív kell legyen.")
    b = {"vc": -1.0 / m}
    if yv:
        b[elotolas] = -yv / m
    if xv:
        b["ap"] = -xv / m
    l = f"kiterjesztett Taylor: T^m = Cv/(vc·{elotolas}^yv·ap^xv), Cv = {Cv:g}, m = {m:g}, yv = {yv:g}, xv = {xv:g}"
    mod = LoglinModell(np.log(Cv) / m, b, doboz, l.replace(".", ","), forras)
    mod.tipus = "kiterjesztett Taylor"
    return mod


def egyszeru_taylor(C_T: float, m: float, doboz=None, forras="") -> LoglinModell:
    """Egyszerű Taylor: vc·T^m = C_T (rögzített előtolás és fogásmélység mellett)."""
    if m <= 0:
        raise ValueError("A Taylor-kitevő (m) pozitív kell legyen.")
    mod = LoglinModell(np.log(C_T) / m, {"vc": -1.0 / m}, doboz,
                       f"egyszerű Taylor: vc·T^m = C_T, C_T = {C_T:g}, m = {m:g}".replace(".", ","), forras)
    mod.tipus = "egyszerű Taylor"
    return mod


class ColdingEltartam(EltartamModell):
    """Colding: ln T = (K − (ln he − H)²/(4M) − ln vc) / (N0 − L·ln he); csak N0 − L·ln he > 0 mellett értelmezett.
    A he-t a műveletelem (esztergálás, Woxén) számolja; a modell változói: vc, he."""
    tipus = "Colding"

    def __init__(self, K, H, M, N0, L, doboz=None, forras="", vnev: str = "vc"):
        # vnev: a sebesség-változó neve (D4 – általános feladatnál a kijelölt fő változó; alapból „vc”)
        super().__init__((vnev, "he"), doboz,
                         f"Colding: K = {K:g}, H = {H:g}, M = {M:g}, N0 = {N0:g}, L = {L:g}".replace(".", ","), forras)
        self.K, self.H, self.M, self.N0, self.L = map(float, (K, H, M, N0, L))
        self.vnev = vnev

    def _nevezo(self, v):
        return self.N0 - self.L * np.log(np.asarray(v["he"], dtype=float))

    def lnT(self, v):
        with np.errstate(all="ignore"):
            X = np.log(np.asarray(v["he"], dtype=float))
            n = self._nevezo(v)
            ertek = (self.K - (X - self.H) ** 2 / (4 * self.M) - np.log(np.asarray(v[self.vnev], dtype=float))) / n
            return np.where(n > 0, ertek, np.nan)

    def ervenyes(self, v):
        return super().ervenyes(v) & (self._nevezo(v) > 0)


class KepletModell(EltartamModell):
    """Szabad képlet (biztonságos értelmezővel). Két alak:
        T = g(vc, f, …)          közvetlen
        vc = g(T, f, …)          inverz (pl. Colding-szerű): T-t numerikusan keressük (felezés ln T-ben, a g-nek
                                 T-ben szigorúan monotonnak kell lennie a [1e-3; 1e5] min tartományban)."""
    tipus = "szabad képlet"

    def __init__(self, szoveg: str, megengedett: Tuple[str, ...], doboz=None, forras=""):
        bal = szoveg.split("=", 1)[0].strip() if "=" in szoveg else "T"
        self.inverz = bal in ("vc", "v_c", "v")
        valt = tuple(megengedett) + (("T",) if self.inverz else ())
        self.keplet = Keplet(szoveg, valt)
        if self.inverz and "T" not in self.keplet.hasznalt:
            raise KepletHiba("Az inverz alakú képletben (vc = …) szerepelnie kell a T éltartamnak.")
        hasznalt = tuple(k for k in megengedett if k in self.keplet.hasznalt) + (("vc",) if self.inverz else ())
        super().__init__(hasznalt, doboz, f"szabad képlet: {szoveg}", forras)
        # tisztán hatványszorzat (monom) → ln T affin a változók logaritmusában: az egzakt megoldó is használható
        # (a „Saját képlet” út S6 pontja); az együtthatók a v = 1 és v = e pontokból pontosak
        if (not self.inverz and "he" not in self.keplet.hasznalt and self.keplet.hasznalt
                and self.keplet.kategoria(self.keplet.hasznalt) == "monom"):
            egy = {k: np.array(1.0) for k in self.keplet.hasznalt}
            b0 = float(self.lnT(egy))
            b = {k: float(self.lnT({**egy, k: np.array(np.e)})) - b0 for k in self.keplet.hasznalt}
            if np.isfinite(b0) and all(np.isfinite(x) for x in b.values()):
                self.log_konvex, self.loglin = True, (b0, b)

    def lnT(self, v):
        if not self.inverz:
            with np.errstate(all="ignore"):
                T = self.keplet(**{k: v[k] for k in self.keplet.hasznalt})
                return np.where(T > 0, np.log(np.where(T > 0, T, 1.0)), np.nan)
        vc = np.asarray(v["vc"], dtype=float)
        egyeb = {k: np.asarray(v[k], dtype=float) for k in self.keplet.hasznalt if k != "T"}
        alak = np.broadcast(vc, *egyeb.values()).shape if egyeb else vc.shape
        lo, hi = np.full(alak, np.log(1e-3)), np.full(alak, np.log(1e5))
        g = lambda lnT: self.keplet(T=np.exp(lnT), **egyeb)
        g_lo, g_hi = g(lo), g(hi)
        csokkeno = g_lo > g_hi
        for _ in range(80):
            k = 0.5 * (lo + hi)
            gk = g(k)
            nagyobb = np.where(csokkeno, gk > vc, gk < vc)       # a gyök k fölött van
            lo, hi = np.where(nagyobb, k, lo), np.where(nagyobb, hi, k)
        bent = np.where(csokkeno, (vc <= g_lo) & (vc >= g_hi), (vc >= g_lo) & (vc <= g_hi))
        return np.where(bent, 0.5 * (lo + hi), np.nan)


def ellenoriz_mintakon(modell: EltartamModell, v_doboz: Dict[str, Tuple[float, float]], n: int = 400, seed: int = 0,
                       fo: str = "vc"):
    """A modell ellenőrzése a doboz véletlen mintáin: T > 0 és véges; T csökkenjen a fő változóval (alapból vc – D4).
    Figyelmeztetések listája."""
    rng = np.random.default_rng(seed)
    v = {k: np.exp(rng.uniform(np.log(lo), np.log(hi), n)) for k, (lo, hi) in v_doboz.items()}
    uzenet = []
    l = np.asarray(modell.lnT(v), dtype=float)
    rossz = ~np.isfinite(l)
    if rossz.any():
        uzenet.append(f"A képlet a megadott tartomány {100 * rossz.mean():.0f}%-ában nem ad pozitív, véges éltartamot."
                      .replace(".", ","))
    if fo in v:
        v2 = dict(v); v2[fo] = v[fo] * 1.01
        l2 = np.asarray(modell.lnT(v2), dtype=float)
        jo = np.isfinite(l) & np.isfinite(l2)
        if jo.any() and np.mean(l2[jo] > l[jo]) > 0.05:
            mivel = "a vágósebességgel" if fo == "vc" else f"a(z) {fo} fő változóval"
            uzenet.append(f"Az éltartam a tartomány egy részén NŐ {mivel} – ellenőrizze a képletet "
                          "(a forgácsolásban ez szokatlan, pl. élrátét-tartomány).")
    return uzenet
