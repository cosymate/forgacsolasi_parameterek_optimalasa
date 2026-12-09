"""Optimálás a D-terv szerint (D.6): tetszőleges műveletelem × tetszőleges éltartam-modell.

Célfüggvények (a műveletelemre eső; a konzulens megjegyzése szerint – egy műveletelemnél nem „darab-”):
    K_m = K_M·t_g + (K_M·t_cs + K_S)·t_g/T      [Ft]   (a műveletelemre eső költség, K_e)
    t_m = t_g + t_cs·t_g/T                       [min]  (a műveletelemre eső idő, t_e)
Ha a műveletelemre eső mellékidő (t_mell, min) meg van adva, a mellékidővel kiegészített változat is: K = K_m + K_M·t_mell,
t_d = t_m + t_mell (az optimum helyét nem változtatja – additív állandó; Somló 1982, 47. o.). D7 (2026-11-26): ez is
műveletelemre vonatkozik; darabköltség/darabidő csak akkor, ha a darabon csak ez az egy műveletelem készül. A kulcsnevek
(K, t_d) a visszafelé kompatibilitás miatt maradnak.

Érvényesség (ervenyesseg): „burok” (alap) – a pontok log-térbeli konvex burka KORLÁT (és a doboz a keresési határ);
„doboz” – csak a doboz (változónkénti min–max) korlát, a burok jelzés; „jelzes” – a doboz és a burok is csak jelzés.
Óvatos optimum (ovatos): T helyett T_óv = exp(μ_lnT − z·σ_lnT) – a modellbizonytalanság figyelembevétele. A felhasználó
VALÓSZÍNŰSÉGET ad meg (javaslat 7, 2026-11-12): P(T ≥ T_óv) = Φ(z), azaz z = Φ⁻¹(p) (84 % → z = 1; 90 % → 1,28;
95 % → 1,64), feltéve, hogy ln T előrejelzési hibája normális eloszlású (Gauss-folyamatnál a modell része; a regressziónál
közelítés). Forrás: a GE-szabadalom (US 10,564,624 B2, 11. hasáb) a sikervalószínűséget („probability of success”)
korlátként kezeli; Horváth–Somló (1979, 2.6, 122–125. o.): a sztochasztikus modell várható értékei és megbízhatósági tartománya.
Megoldók: GA és PSO (azonos seed, a normált log-térben), és ha a feladat log-konvex (hatványfüggvényes éltartam + monom
korlátok), az egzakt megoldó; a választás és az egyezés-ellenőrzés a B8 portfólió szabályai szerint.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np

from .folyamat import Gazdasagi, Gep
from .genetikus import GABeallitas, ga_minimalizal
from .muveletelem.alap import Korlatadat, Muveletelem, Szerszamadat
from .portfolio import EGYEZES, KIS_ELTERES, TOVABBI_SEEDEK, valaszt
from .raj import PSOBeallitas, raj_minimalizal

NEV = {"ga": "GA", "pso": "PSO", "egzakt": "Egzakt", "cellas": "Cellás rács"}
JELZES_SZOVEG = {"egyezik": "a megoldók egyeznek ✓", "kis eltérés": "kis eltérés a megoldók között (≤ 0,1%)",
                 "nem egyezik": "a megoldók nem egyeznek – az eredmény bizonytalan"}


@dataclass
class OptFeladat:
    muveletelem: Muveletelem
    geometria: Dict
    gep: Gep
    gazd: Gazdasagi
    eltartam: object                                   # EltartamModell
    szerszam: Szerszamadat = field(default_factory=Szerszamadat)
    korlat: Korlatadat = field(default_factory=Korlatadat)
    ervenyesseg: str = "burok"                         # burok | doboz | jelzes
    ovatos: bool = False
    z: float = 1.0
    rogzitett: Dict[str, float] = field(default_factory=dict)   # a pontokból nem azonosítható döntési változók
    pontok: Optional[object] = None                    # a modell pontjai (legközelebbi pont távolságához)
    seed: int = 1
    fo_valtozo: Optional[str] = None                   # D4: a fő (sebesség jellegű) változó; None → „vc” / az első


def fo_nev(fel: OptFeladat) -> str:
    """A feladat fő változója (D4/S58): a feladatban rögzített, különben a „vc”, különben az első döntési változó."""
    from .eltartam.modell import fo_valtozo
    if fel.fo_valtozo:
        return fel.fo_valtozo
    return fo_valtozo([v.nev for v in fel.muveletelem.valtozok])[0]


def z_valoszinusegbol(p: float) -> float:
    """Óvatos optimum: a kért P(T ≥ T_óv) valószínűséghez tartozó z (egyoldali normális kvantilis)."""
    from scipy.stats import norm
    return float(norm.ppf(p))


def valoszinuseg_zbol(z: float) -> float:
    from scipy.stats import norm
    return float(norm.cdf(z))


# ---------------------------------------------------------------------- előkészítés
def _hasznalt_valtozok(modell, m=None) -> set:
    v = set(modell.valtozok)
    if "he" in v:                                       # a Colding he-je a döntési változókból számolódik
        v |= m.he_fuggesei() if hasattr(m, "he_fuggesei") else {"f", "ap"}
    return v


def elokeszit(fel: OptFeladat):
    """(geometria, szabad változók határai {név: (lo, hi)}, rögzített {név: érték}, üzenetek)."""
    m, uzenet = fel.muveletelem, []
    g = m.geometria(fel.geometria)
    hat = m.keresesi_hatarok(g, fel.szerszam, fel.gep)
    rog = dict(fel.rogzitett)
    hasznalt = _hasznalt_valtozok(fel.eltartam, m)
    for v in m.valtozok:
        if v.nev in rog:
            continue
        if v.nev not in hasznalt:
            lo, hi = fel.eltartam.doboz.get(v.nev, (None, None))
            if lo is not None and abs(lo - hi) < 1e-12:
                rog[v.nev] = lo
            else:
                raise ValueError(f"{v.cimke} nem szerepel az éltartam-összefüggésben – adja meg a rögzített értékét "
                                 "(különben az optimálás a tartomány szélére tolná).")
    szabad = {}
    for v in m.valtozok:
        if v.nev in rog:
            continue
        lo0, hi0 = lo, hi = hat[v.nev]
        dlo = dhi = None
        if fel.ervenyesseg in ("burok", "doboz") and v.nev in fel.eltartam.doboz:
            dlo, dhi = fel.eltartam.doboz[v.nev]
            lo, hi = max(lo, dlo), min(hi, dhi)
        if lo > hi:
            sz = lambda x: f"{x:.4g}".replace(".", ",")
            honnan = ("az 1. lépésben megadott tartománya" if getattr(fel.muveletelem, "altalanos", False)
                      else "a gép és a szerszám szerint")
            uzenet.append(f"A(z) {v.cimke} megengedett tartománya üres: {honnan} {sz(lo0)}–{sz(hi0)} "
                          + (f"{v.egyseg}, az éltartam-összefüggés érvényességi tartománya viszont {sz(dlo)}–{sz(dhi)} "
                             f"{v.egyseg}." if dlo is not None else f"{v.egyseg}."))
        szabad[v.nev] = (lo, hi)
    return g, szabad, rog, uzenet


# ---------------------------------------------------------------------- kiértékelés
def ertekel(fel: OptFeladat, x: Dict, g: Optional[Dict] = None) -> Dict:
    """Vektorizált kiértékelés: jellemzők, T (és sávja), K_m, t_m (K, t_d), kihasználtságok, sértés, ok."""
    m, mod = fel.muveletelem, fel.eltartam
    g = g or m.geometria(fel.geometria)
    x = {k: np.asarray(v, dtype=float) for k, v in x.items()}
    jell = m.jellemzok(x, g, fel.szerszam, fel.gep)
    v = m.eltartam_bemenet(x, g, fel.szerszam)
    with np.errstate(all="ignore"):
        lnT = np.asarray(mod.lnT(v), dtype=float)
        sz = mod.lnT_szoras(v)
        lnT_cel = lnT - fel.z * sz if (fel.ovatos and sz is not None) else lnT
        T, T_cel = np.exp(lnT), np.exp(lnT_cel)
    t_g = jell["t_g"]
    gz = fel.gazd
    with np.errstate(all="ignore"):
        K_m = gz.K_M * t_g + (gz.K_M * gz.t_cs + gz.K_S) * t_g / T_cel
        t_m = t_g + gz.t_cs * t_g / T_cel
    ki = dict(x)
    ki.update(jell)
    ki.update(T=T, lnT=lnT, K_m=K_m, t_m=t_m, K=K_m + gz.K_M * (gz.t_mell or 0.0), t_d=t_m + (gz.t_mell or 0.0))
    if fel.ovatos and sz is not None:
        ki["T_ovatos"] = T_cel
    if sz is not None:
        ki["lnT_szoras"] = np.asarray(sz, dtype=float) + 0.0 * lnT
    kh = m.korlatok(jell, x, g, fel.szerszam, fel.gep, fel.korlat)
    if fel.korlat.T_min is not None:
        kh["T_min"] = fel.korlat.T_min / T
    if fel.korlat.T_max is not None:
        kh["T_max"] = T / fel.korlat.T_max
    alak = np.broadcast(*x.values(), lnT).shape
    # érvényesség: burok (korlát vagy jelzés), doboz a nem döntési modellváltozókra (pl. ap a geometriából)
    d = mod.burok_tavolsag(v) if mod.burok is not None else None
    if d is not None:
        ki["burok_tav"] = np.asarray(d, dtype=float) + 0.0 * lnT
        if fel.ervenyesseg == "burok":
            kh["burok"] = 1.0 + ki["burok_tav"]
    if fel.ervenyesseg in ("burok", "doboz"):
        for k, (lo, hi) in mod.doboz.items():
            if k in v and k not in x:
                ertek = np.asarray(v[k], dtype=float) + 0.0 * lnT
                kh[f"doboz_{k}_max"] = ertek / hi
                kh[f"doboz_{k}_min"] = lo / ertek
    ok = np.ones(alak, dtype=bool)
    sertes = np.zeros(alak)
    for k, val in kh.items():
        val = np.broadcast_to(np.asarray(val, dtype=float), alak)
        kh[k] = val
        ok &= val <= 1.0 + 1e-9
        sertes += np.maximum(0.0, np.nan_to_num(val, nan=1e6) - 1.0 - 1e-9)
    ervenyes = np.broadcast_to(np.asarray(mod.ervenyes(v), dtype=bool), alak) & np.isfinite(T_cel)
    ok &= ervenyes
    sertes += np.where(ervenyes, 0.0, 1.0)
    ki.update(kihasznaltsag=kh, ok=ok, sertes=sertes)
    return ki


def diagnozis(fel: OptFeladat, n: int = 4000, seed: int = 0) -> Dict:
    """Ha nincs megengedett megoldás: MIÉRT? (H2 – célzott hibaüzenethez). A keresési tartomány véletlen mintáin megnézi,
    melyik korlát hol teljesül. Visszaad: {uzenetek (üres tartomány stb.), sehol (korlátkódok, amelyek SEHOL nem
    teljesülnek), aranyok {korlát: a mintapontok hány %-án teljesül}, modell_ervenytelen (az éltartam sehol sem értelmezett)}."""
    g, szabad, rog, uzenet = elokeszit(fel)
    ki = {"uzenetek": list(uzenet), "sehol": [], "aranyok": {}, "modell_ervenytelen": False}
    if not szabad or any(lo > hi for lo, hi in szabad.values()):
        return ki
    rng = np.random.default_rng(seed)
    x = {k: np.exp(rng.uniform(np.log(lo), np.log(hi), n)) for k, (lo, hi) in szabad.items()}
    x.update({k: np.full(n, v) for k, v in rog.items()})
    e = ertekel(fel, x, g)
    v = fel.muveletelem.eltartam_bemenet(x, g, fel.szerszam)
    ervenyes = np.asarray(fel.eltartam.ervenyes(v), dtype=bool) & np.isfinite(e["T"])
    ki["modell_ervenytelen"] = not bool(np.any(ervenyes))
    for k, val in e["kihasznaltsag"].items():
        arany = float(np.mean(np.asarray(val) <= 1.0 + 1e-9))
        ki["aranyok"][k] = arany
        if arany == 0.0:
            ki["sehol"].append(k)
    return ki


# ---------------------------------------------------------------------- egy pont eredménye
def pont(fel: OptFeladat, x: Dict, cel: str = "K_m", g=None) -> Dict:
    """Egy (döntésiváltozó-)pont teljes eredménye skalárokkal + aktív korlátok, érvényesség, jelzések."""
    g = g or fel.muveletelem.geometria(fel.geometria)
    e = ertekel(fel, {k: float(v) for k, v in x.items()}, g)
    ki = {k: float(v) for k, v in e.items() if k not in ("kihasznaltsag", "ok", "sertes")}
    ki["kihasznaltsag"] = {k: float(v) for k, v in e["kihasznaltsag"].items()}
    ki["aktiv_korlatok"] = [k for k, v in ki["kihasznaltsag"].items() if v >= 0.99]
    ki["megengedett"] = bool(e["ok"])
    ki["cel"] = cel
    s = ki.get("lnT_szoras")
    if s is not None:
        ki["T_sav"] = (float(np.exp(ki["lnT"] - s)), float(np.exp(ki["lnT"] + s)))      # ±1 szórás
    jel = []
    mod = fel.eltartam
    if "burok_tav" in ki:
        ki["burkon_belul"] = ki["burok_tav"] <= 1e-9
        if not ki["burkon_belul"]:
            jel.append("a mért pontok által lefedett tartományon kívül – extrapolált (a pontok konvex burka)")
    v = fel.muveletelem.eltartam_bemenet({k: float(x[k]) for k in x}, g, fel.szerszam)
    for k, (lo, hi) in mod.doboz.items():
        if k in v:
            val = float(v[k])
            if val < lo * (1 - 1e-6) or val > hi * (1 + 1e-6):
                jel.append(f"{k} a modell tartományán kívül ({val:.4g}; tartomány {lo:.4g}–{hi:.4g})".replace(".", ","))
            elif val <= lo * 1.01 or val >= hi * 0.99:
                jel.append(f"{k} a modell tartományának határán")
    if fel.pontok is not None and len(fel.pontok):
        L = []
        for k in mod.valtozok:
            if k in fel.pontok:
                L.append((np.log(fel.pontok[k].to_numpy(float)), np.log(float(v[k]))))
        if L:
            d = np.sqrt(sum((a - b) ** 2 for a, b in L))
            ki["legkozelebbi_pont_log_tav"] = float(np.min(d))
    ki["jelzesek"] = jel
    return ki


# ---------------------------------------------------------------------- megoldók
def _problema(fel: OptFeladat, cel: str):
    g, szabad, rog, uzenet = elokeszit(fel)
    nevek = list(szabad)
    lo = np.log([szabad[k][0] for k in nevek]) if nevek else np.array([])
    hi = np.log([szabad[k][1] for k in nevek]) if nevek else np.array([])

    def dekodol(X):
        P = np.exp(lo + np.atleast_2d(X) * (hi - lo))
        x = {k: P[:, i] for i, k in enumerate(nevek)}
        x.update({k: np.full(P.shape[0], v) for k, v in rog.items()})
        return x

    def kiertekel(X):
        e = ertekel(fel, dekodol(X), g)
        return e[cel], e["sertes"]

    return g, nevek, rog, lo, hi, dekodol, kiertekel, uzenet


def van_szoras(mod) -> bool:
    """Ad-e a modell ln T-szórást (bizonytalanságot)? Képletes modellnél nem – ott az óvatos optimum hatástalan
    [integrációs hibakeresés, 2026-11-12: σ nélkül az óvatos kapcsoló feleslegesen kizárta az egzakt megoldót]."""
    try:
        v = {k: np.array([1.0]) for k in mod.valtozok}
        return mod.lnT_szoras(v) is not None
    except Exception:
        return True


def darabos_log_konkav(mod) -> bool:
    """Szakaszos (darabonként log-lineáris) éltartam-modell, amely a szakaszok minimuma (ln T konkáv) – javaslat 8."""
    return bool(getattr(mod, "log_konkav", False) and hasattr(mod, "darabok"))


def log_konvex_feladat(fel: OptFeladat) -> bool:
    """Log-változókban konvex-e a feladat (→ az egzakt megoldó a globális optimumot adja): hatványfüggvényes éltartam,
    VAGY szakaszos modell a szakaszok minimumaként (ekkor a felső éltartam-korlát – T ≤ T_max – nem konvex, kizárja);
    monom/posinom korlátok; nincs óvatos optimum (a helyfüggő σ elrontja az alakot)."""
    if (fel.ovatos and fel.z != 0 and van_szoras(fel.eltartam)) or not fel.muveletelem.log_konvex_korlatok(fel.szerszam):
        return False
    if getattr(fel.eltartam, "log_konvex", False):
        return True
    return darabos_log_konkav(fel.eltartam) and fel.korlat.T_max is None


def _korlat_fv(fel, g, x_of):
    def G(z):
        x = x_of(z)
        e = ertekel(fel, x, g)
        gg = [-np.log(max(float(v), 1e-300)) for k, v in e["kihasznaltsag"].items() if k != "burok"]
        if "burok" in e["kihasznaltsag"]:
            v = fel.muveletelem.eltartam_bemenet(x, g, fel.szerszam)
            lap = fel.eltartam.burok.lapok(**{k: v[k] for k in fel.eltartam.burok.tengelyek})
            gg += list(-np.asarray(lap, dtype=float).ravel())
        return np.array(gg)
    return G


def _egzakt(fel: OptFeladat, cel: str, g, nevek, rog, lo, hi):
    """Log-konvex feladat: SLSQP log-változókban (forgacs_opt.egzakt._mag); a burok lapjai külön affin korlátok.
    Szakaszos, konkáv modellnél (a szakaszok minimuma) az epigráf-alak: lásd `_egzakt_darabos`."""
    from .egzakt import _mag
    if not nevek or np.any(lo > hi):
        return None
    if not getattr(fel.eltartam, "log_konvex", False) and darabos_log_konkav(fel.eltartam):
        return _egzakt_darabos(fel, cel, g, nevek, rog, lo, hi)

    def x_of(z):
        x = {k: float(np.exp(z[i])) for i, k in enumerate(nevek)}
        x.update(rog)
        return x

    def J(z):
        return float(ertekel(fel, x_of(z), g)[cel])

    r = _mag(J, _korlat_fv(fel, g, x_of), lo, hi)
    if r is None:
        return None
    return {k: float(np.exp(r[0][i])) for i, k in enumerate(nevek)}, r[2]


def _egzakt_darabos(fel: OptFeladat, cel: str, g, nevek, rog, lo, hi):
    """Javaslat 8: T = min_j T_j (T_j monom) → a célfüggvény J = max_j J_j, ahol J_j a j-edik szakasz egyenesével számolt
    költség (ill. idő) – mind posinom. EPIGRÁF-ALAK (Boyd et al. 2007, 84–86. o.): minimalizálandó σ a log-változókban,
    ln J_j(z) ≤ σ minden j-re + a feladat többi korlátja; ez sima, konvex feladat → SLSQP, több kezdőpontból."""
    from itertools import product
    from scipy.optimize import minimize
    from .eltartam.modell import LoglinModell
    darab_fel = [replace(fel, eltartam=LoglinModell(b0, b), ovatos=False) for b0, b in fel.eltartam.darabok()]
    d = len(nevek)

    def x_of(z):
        x = {k: float(np.exp(z[i])) for i, k in enumerate(nevek)}
        x.update(rog)
        return x

    hivas = [0]

    def lnJ(z):
        hivas[0] += 1
        x = x_of(z)
        return np.array([np.log(max(float(ertekel(f, x, g)[cel]), 1e-300)) for f in darab_fel])

    G = _korlat_fv(fel, g, x_of)
    kezdo = [0.5 * (lo + hi)] + [lo + (hi - lo) * np.array(p) for p in product((0.2, 0.8), repeat=d)][:4]
    legjobb = None
    for z0 in kezdo:
        s0 = float(np.max(lnJ(z0))) + 0.1
        try:
            r = minimize(lambda y: y[-1], np.append(z0, s0), method="SLSQP",
                         bounds=list(zip(lo, hi)) + [(s0 - 50.0, s0 + 50.0)],
                         constraints=[{"type": "ineq", "fun": lambda y: y[-1] - lnJ(y[:-1])},
                                      {"type": "ineq", "fun": lambda y: G(y[:-1])}],
                         options={"ftol": 1e-14, "maxiter": 1000})
        except Exception:
            continue
        z = r.x[:-1]
        if not (np.all(G(z) >= -1e-9) and np.all(np.isfinite(lnJ(z)))):
            continue
        v = float(np.max(lnJ(z)))
        if legjobb is None or v < legjobb[1]:
            legjobb = (z, v)
    if legjobb is None:
        return None
    return {k: float(np.exp(legjobb[0][i])) for i, k in enumerate(nevek)}, hivas[0]


CELLAK = {1: (12, 40), 2: (6, 16), 3: (4, 8)}      # változószám → (cella / tengely, rácspont / cella / tengely)
CELLAS_MAX = 3            # a cellás rács csak ennyi változóig fut (a cellaszámok csak 1–3-ra megadva – S30; V-2)
N_TESZTELT = 3            # V-2: ennyi döntési változóig ellenőrzött a keresés. IDEIGLENES (2026-11-19): az S57 szabálya a V-2
#                           próbafeladaton egyetlen n-re sem teljesült (a GA önmagában n = 3-tól, a GA–PSO egyezés már n = 2-től
#                           bukik); 3 = az a tartomány, amelyben minden valós validációs eset fut és a portfólió egyezett.
#                           A végleges értékről a felhasználó dönt (CLAUDE.md V-2, „V-2 VÉGREHAJTÁSA”).


def valtozoszam_figyelmeztetes(n: int) -> list:
    """V-2: üzenetek a döntési változók száma szerint (a tesztelt tartomány fölött; a cellás rács határa fölött)."""
    ki = []
    if n > N_TESZTELT:
        ki.append(f"{n} döntési változó: a program {N_TESZTELT} változóig ellenőrzött, a keresés eredménye kevésbé "
                  "megbízható.")
    return ki


VISSZAVETIT_LEPES = 60     # felezési lépések (a szakasz hossza 2⁻⁶⁰-szorosára szűkül – gépi pontosság; S59)


def _visszavetit(kiertekel, x0, z):
    """D3/S59: a megengedett x0 és a parányi korlátsértéssel leállt z közti szakaszon a z-hez legközelebbi megengedett
    pont felezéssel: x(t) = x0 + t·(z − x0), a legnagyobb t ∈ [0, 1], amelynél a sértés 0. Visszaad: (pont, cél, sértés,
    kiértékelésszám). Ha a sértés a szakaszon nem monoton, a felezés egy megengedett pontot ad (nem feltétlenül a
    legnagyobb t-t) – az eredményt a hívó a rácspont értékével veti össze."""
    x0, z = np.asarray(x0, float), np.asarray(z, float)
    a, b = 0.0, 1.0                                    # a: megengedett, b: nem megengedett
    for _ in range(VISSZAVETIT_LEPES):
        t = 0.5 * (a + b)
        _, s = kiertekel((x0 + t * (z - x0))[None, :])
        if float(np.asarray(s).ravel()[0]) <= 0:
            a = t
        else:
            b = t
    p = x0 + a * (z - x0)
    jj, ss = kiertekel(p[None, :])
    return p, float(np.asarray(jj).ravel()[0]), float(np.asarray(ss).ravel()[0]), VISSZAVETIT_LEPES + 1


def _cellas(fel: OptFeladat, cel: str, kiertekel, nevek, dekodol, g):
    """Cellás optimumkeresés (R-terv R4, a konzulens rajza szerint; O1): a megengedett tartomány (log-skálán) cellákra
    osztva, cellánként sűrű rács → a cella legjobb megengedett pontja → helyi finomítás onnan (SLSQP a korlátokkal,
    log-kihasználtságban) → a különböző helyi minimumok listája és a globális optimum. 1–3 változónál a sűrű rács
    gyakorlatilag garancia arra, hogy egyik völgy sem marad ki (a GA/PSO ellenőrzése); a szakaszos modell töréspontjainál
    (nem deriválható) a rács önmagában is megbízható."""
    from scipy.optimize import minimize
    d = len(nevek)
    if not 1 <= d <= CELLAS_MAX:
        return None
    nc, nm = CELLAK[d]
    tengely = (np.arange(nc * nm) + 0.5) / (nc * nm)
    racs = np.stack(np.meshgrid(*[tengely] * d, indexing="ij"), axis=-1).reshape(-1, d)
    J, S = kiertekel(racs)
    J, S = np.asarray(J, float), np.asarray(S, float)
    kiert = [len(racs)]
    cid = np.ravel_multi_index(np.minimum((racs * nc).astype(int), nc - 1).T, (nc,) * d)
    jo = (S <= 0) & np.isfinite(J)
    jeloltek = []
    for c in np.unique(cid[jo]):
        idx = np.where(jo & (cid == c))[0]
        i = idx[np.argmin(J[idx])]
        jeloltek.append((float(J[i]), racs[i]))
    if not jeloltek:
        return None
    jeloltek.sort(key=lambda r: r[0])

    def ert(z):
        kiert[0] += 1
        return ertekel(fel, dekodol(np.clip(z, 0.0, 1.0)[None, :]), g)

    def JJ(z):
        v = float(np.asarray(ert(z)[cel]).ravel()[0])
        return v if np.isfinite(v) else 1e12

    def GG(z):
        kh = np.array([float(np.asarray(v).ravel()[0]) for v in ert(z)["kihasznaltsag"].values()])
        return -np.log(np.clip(np.nan_to_num(kh, nan=1e6), 1e-300, None)) if len(kh) else np.array([1.0])

    lokalis = []
    for j0, x0 in jeloltek[:6]:
        try:
            r = minimize(JJ, x0, method="SLSQP", bounds=[(0.0, 1.0)] * d,
                         constraints=[{"type": "ineq", "fun": GG}], options={"maxiter": 200, "ftol": 1e-12})
            z = np.clip(r.x, 0.0, 1.0)
        except Exception:
            z = x0
        jj, ss = kiertekel(z[None, :])
        jj, ss = float(np.asarray(jj).ravel()[0]), float(np.asarray(ss).ravel()[0])
        if ss > 0 and np.isfinite(jj):
            # D3 (CLAUDE.md „V-2 DÖNTÉS”, 2026-11-19): aktív (pl. összeg-) korlátnál az SLSQP a határon parányi sértéssel
            # áll le (pl. 2·10⁻⁶ kihasználtságban) – ilyenkor a pont a cella MEGENGEDETT kiinduló rácspontja felé
            # visszavetítve (felezés a szakaszon), a megengedettség tűrése változatlanul az ertekel() 1 + 10⁻⁹-e (S28).
            # Korábban a rácspontra esett vissza, és a cellás eredmény a határtól messze maradt (S59).
            z, jj, ss, n_vv = _visszavetit(kiertekel, x0, z)
            kiert[0] += n_vv
        if ss > 0 or not np.isfinite(jj) or jj > j0:
            z, jj = x0, j0
        # több cellából ugyanabba a völgybe jutva: összevonás normált távolság szerint
        if all(np.max(np.abs(z - l[1])) > 0.02 for l in lokalis):
            lokalis.append((jj, z))
        else:
            k = next(i for i, l in enumerate(lokalis) if np.max(np.abs(z - l[1])) <= 0.02)
            if jj < lokalis[k][0]:
                lokalis[k] = (jj, z)
    lokalis.sort(key=lambda r: r[0])
    P = dekodol(np.array([z for _, z in lokalis]))
    lok = [{**{k: float(P[k][i]) for k in nevek}, cel: float(jj)} for i, (jj, _) in enumerate(lokalis)]
    return lokalis[0][1], kiert[0], lok

def futtat_egy(fel: OptFeladat, cel: str, megoldo: str, seed: Optional[int] = None) -> Optional[Dict]:
    t0 = time.perf_counter()
    g, nevek, rog, lo, hi, dekodol, kiertekel, uzenet = _problema(fel, cel)
    if any(l > h for l, h in zip(lo, hi)):
        return None
    seed = fel.seed if seed is None else seed
    if not nevek:                                   # minden változó rögzített
        x = dict(rog); kiert = 1; it = 0
    elif megoldo == "egzakt":
        r = _egzakt(fel, cel, g, nevek, rog, lo, hi)
        if r is None:
            return None
        x, kiert = r
        x.update(rog); it = 0
    elif megoldo == "cellas":
        r = _cellas(fel, cel, kiertekel, nevek, dekodol, g)
        if r is None:
            return None
        P = dekodol(r[0][None, :])
        x = {k: float(P[k][0]) for k in P}
        kiert, lokalis, it = r[1], r[2], 0
    else:
        if megoldo == "ga":
            r = ga_minimalizal(kiertekel, len(nevek), GABeallitas(seed=seed))
        elif megoldo == "pso":
            r = raj_minimalizal(kiertekel, len(nevek), PSOBeallitas(seed=seed))
        else:
            raise ValueError(f"Ismeretlen megoldó: {megoldo!r}")
        if r["sertes"] > 0:
            return None
        P = dekodol(r["x"])
        x = {k: float(P[k][0]) for k in P}
        kiert, it = r["kiertekelesek"], r["generaciok"]
    ki = pont(fel, x, cel, g)
    if not ki["megengedett"]:
        return None
    ki.update(megoldo=megoldo, seed=seed if megoldo in ("ga", "pso") else None, kiertekelesek=int(kiert),
              ido=time.perf_counter() - t0, figyelmeztetesek=uzenet)
    if megoldo == "cellas":
        ki["lokalis_minimumok"] = lokalis
    return ki


def optimalizal(fel: OptFeladat, cel: str = "K_m", megoldo: str = "auto") -> Dict:
    """Portfólió (B8 szabályai): {'eredmenyek': {megoldó: eredmény | None}, 'ajanlott', 'egyezes', 'max_elteres_pct',
    'ujrafuttatva', 'indoklas', 'nem_alkalmazhato'}; egyetlen megoldónál ugyanez egy elemmel."""
    nem_alk = {}
    if megoldo == "auto":
        jeloltek = ["ga", "pso"]
        n_szabad = len(elokeszit(fel)[1])
        if 1 <= n_szabad <= CELLAS_MAX:                  # O1/R4: kevés változónál cellás rács is (ellenőrző réteg)
            jeloltek.append("cellas")
        elif n_szabad > CELLAS_MAX:
            nem_alk["cellas"] = (f"{n_szabad} szabad döntési változó: a cellás rács csak {CELLAS_MAX} változóig fut – "
                                 "csak a GA és a PSO keresett (log-konvex esetben az egzakt megoldó is)")
        if log_konvex_feladat(fel):
            jeloltek.append("egzakt")
        elif hasattr(fel.eltartam, "darabok") and not darabos_log_konkav(fel.eltartam):
            nem_alk["egzakt"] = ("szakaszos modell, de nem a szakaszok minimuma (a meredekség valamelyik töréspontnál nő) – "
                                 "nem log-konvex")
        else:
            nem_alk["egzakt"] = ("az éltartam-modell nem hatványfüggvény" if not (getattr(fel.eltartam, "log_konvex", False)
                                                                              or darabos_log_konkav(fel.eltartam))
                                 else "a korlátok, a felső éltartam-korlát vagy az óvatos optimum miatt nem log-konvex")
    elif megoldo == "egzakt" and not log_konvex_feladat(fel):
        # [integrációs hibakeresés, 2026-11-12] kifejezetten kért egzakt megoldó nem log-konvex feladaton: az SLSQP csak
        # helyi optimumot adna, amelyet az indoklás tévesen globálisnak nevezne → helyette az automatikus portfólió
        nem_alk["egzakt"] = ("a feladat nem log-konvex (az éltartam-modell nem hatványfüggvény, vagy a korlátok / az óvatos "
                             "optimum miatt) – az egzakt megoldó itt csak helyi optimumot adna; helyette GA + PSO + cellás rács")
        jeloltek = ["ga", "pso"] + (["cellas"] if 1 <= len(elokeszit(fel)[1]) <= CELLAS_MAX else [])
    else:
        jeloltek = [megoldo]
    eredm = {m: futtat_egy(fel, cel, m) for m in jeloltek}
    ujra = False
    jok = [e[cel] for e in eredm.values() if e]
    elteres = lambda vals: 100 * (max(vals) - min(vals)) / abs(min(vals)) if len(vals) > 1 else 0.0
    if len(jeloltek) > 1 and jok and elteres(jok) > EGYEZES:
        ujra = True
        for m in ("ga", "pso"):
            for s in range(fel.seed + 1, fel.seed + 1 + TOVABBI_SEEDEK):
                e = futtat_egy(fel, cel, m, s)
                if e is not None and (eredm[m] is None or e[cel] < eredm[m][cel]):
                    eredm[m] = e
        jok = [e[cel] for e in eredm.values() if e]
    ajanlott = valaszt(eredm, cel)
    me = elteres(jok) if jok else 0.0
    egyezes = None
    if len(jeloltek) > 1 and ajanlott:
        egyezes = "egyezik" if me <= EGYEZES else "kis eltérés" if me <= KIS_ELTERES else "nem egyezik"
    indoklas = ""
    if ajanlott:
        indoklas = f"Ajánlott: {NEV[ajanlott]}" + (
            " (log-konvex feladat: az egzakt megoldás a globális optimum)" if ajanlott == "egzakt" else
            " (egyező eredmény mellett a kevesebb kiértékelést igénylő)" if egyezes == "egyezik" else "")
    if megoldo == "egzakt" and "egzakt" in nem_alk:
        indoklas += f". A kért egzakt megoldó nem alkalmazható: {nem_alk['egzakt']}."
    return {"eredmenyek": eredm, "ajanlott": ajanlott, "egyezes": egyezes, "max_elteres_pct": me,
            "ujrafuttatva": ujra, "indoklas": indoklas, "nem_alkalmazhato": nem_alk}
