"""Szabad szimbolikus regresszió (SZ-TERV, döntés 2026-11-06): a pontokból a program nem csak ismert alakú modelleket
illeszt, hanem genetikus programozással MAGÁT A KÉPLETALAKOT is keresi (Poli–Langdon–McPhee 2008: A Field Guide to
Genetic Programming – kifejezésfa 9. o., szimbolikus regresszió 114. o., bloat 101. és 139. o.; Schmidt–Lipson 2009, 81. o.).

Célváltozó: y = ln T. Építőkövek (terminálisok): z_k = ln(v_k / c_k) és u_k = v_k / c_k, ahol c_k a pontok mértani közepe
(3 értékes jegyre kerekítve – a képlet így olvasható), valamint számok. Műveletek: + − × ÷, x², exp, ln.
A képlet egy kifejezésfa g(x); minden fához LINEÁRIS SKÁLÁZÁS tartozik (Keijzer 2003 – ellenőrizendő): y ≈ a + b·g(x),
a és b zárt alakban (legkisebb négyzetek) → a keresés a függvény ALAKJÁT keresi, a szintet és a meredekséget nem.

Keresés (a betanító pontokon): fitnesz = normált MSE + λ·méret (λ = 0,001: ENYHE bonyolultsági büntetés a fák korlátlan
növekedése – „bloat” – ellen; ez belső beállítás, NEM a rangsor része); versenyszelekció (5), részfa-keresztezés,
részfa-, pont- és „hoist”-mutáció, állandó-perturbáció, elitizmus. A kiinduló népességben a Taylor-alak is szerepel
(a log-lineáris modell szerkezete) → a keresés legalább a klasszikus modelltől indul. Méretenként a legjobb képlet a
„hírességek csarnokába” kerül (Pareto-front: méret – hiba).

Rangsor (döntés 2026-11-06, a megvalósításkor pontosítva): a hibát olyan pontokon mérjük, amelyek sem a képlet
keresésében, sem az állandók illesztésében nem vettek részt – a betanító hiba szerint mindig a legbonyolultabb nyerne
(túlillesztés). Egyetlen félretett ellenőrző halmaz helyett 5-SZÖRÖS KERESZTVALIDÁCIÓ: a pontok (ln T szerint
rétegezve) 5 hajtásra oszlanak; hajtásonként a TELJES képletkeresés a többi 4 hajtáson fut, a front képleteinek
(és a Taylor-alaknak) a számállandói ott finomhangolva (scipy least_squares), és a kihagyott hajtáson mérve. Így minden
pont pontosan egyszer ellenőrző pont. [Ok: 20–30 pontnál 5–8 félretett pont hibája túl zajos – a próbán emiatt egy
túl egyszerű, az előtolást elhagyó képlet nyert.] Eredmény: a kereszt-validált hiba a képlet bonyolultságának (méretének)
függvényében; EGY-STANDARD-HIBA SZABÁLY: a legkisebb hibától egy standard hibán belüli legkisebb méret nyer, és az
ÖSSZES ponton futó keresés legjobb, legfeljebb ekkora képlete az ajánlott képlet (egyetlen képlet; a többi a
Részletekben). Fizikailag nem hihető jelölt (a pontok dobozában nem véges, „elrobban”, T nő a vc-vel a doboz > 5%-án,
vagy nem csökken vele) nem választható. A bizonytalanság σ(ln T) = a kereszt-validált hiba RMSE-je (állandó sáv – a
döntési sávhoz). Csak sok pontnál értelmes (SZ_MIN_PONT); kevés ponton a kiválasztás a zajra illeszkedne.
"""
from __future__ import annotations

import time
from functools import lru_cache
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..eltartam.modell import KepletModell

SZ_MIN_PONT = 20                 # e pontszám alatt a mód nem választható (felület: letiltott gomb)
SZ_AJANLOTT_PONT = 30
K_HAJTAS = 5                     # keresztvalidáció (ESL 242–243. o.: „Typical choices of K are 5 or 10”); a teljes keresés hajtásonként újrafut
LAMBDA = 1e-3                    # enyhe bonyolultsági büntetés (bloat ellen) – csak a keresésen belül
MAX_MERET = 25
MAX_MELYSEG = 7
NEPESSEG = 500                   # Poli–Langdon–McPhee 2008, 26. o.: „the population size should be at least 500”
# operátorarányok: a részfa-keresztezés a legnagyobb (80 %; a forrás szerint hagyományosan 90 %, de a keresztezés és
# különféle mutációk 50–50 keveréke is jól működik – 26. o.)
GENERACIOK = 50                  # Poli et al. 2008, 27. o.: „typically … between ten and fifty” – a felső érték [100 ELAVULT, W2]
KEZDO_MELYSEG = (2, 6)           # „ramped half-and-half” 2–6 mélység: Poli et al. 2008, 26. o. [2–5 ELAVULT, W3]
TURELEM = 25
IDOKORLAT = 8.0                  # s / futás (6 futás: 5 hajtás + a végső) – a felület élő előnézete miatt
BIN = ("+", "-", "*", "/")
UN = ("sq", "exp", "log")
ARITAS = {**{o: 2 for o in BIN}, **{o: 1 for o in UN}}


# ---------------------------------------------------------------------- kifejezésfa
def ert(fa, Z, U):
    """A fa értéke (numpy). Z, U: a terminálisok tömbjei változónként."""
    op = fa[0]
    if op == "z":
        return Z[fa[1]]
    if op == "u":
        return U[fa[1]]
    if op == "c":
        return np.float64(fa[1])                    # numpy-szám: 0-val osztás → inf (nem kivétel)
    a = ert(fa[1], Z, U)
    if op == "sq":
        return a * a
    if op == "exp":
        return np.exp(a)
    if op == "log":
        return np.log(a)
    b = ert(fa[2], Z, U)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a / b


@lru_cache(maxsize=200_000)
def meret(fa) -> int:
    return 1 + sum(meret(x) for x in fa[1:] if isinstance(x, tuple))


@lru_cache(maxsize=200_000)
def melyseg(fa) -> int:
    gy = [x for x in fa[1:] if isinstance(x, tuple)]
    return 1 + (max(melyseg(x) for x in gy) if gy else 0)


@lru_cache(maxsize=200_000)
def _utlista(fa):
    return tuple(utak(fa))


def utak(fa, ut=()):
    yield ut, fa
    for i, gy in enumerate(fa[1:], 1):
        if isinstance(gy, tuple):
            yield from utak(gy, ut + (i,))


def csere(fa, ut, uj):
    if not ut:
        return uj
    i = ut[0]
    l = list(fa)
    l[i] = csere(fa[i], ut[1:], uj)
    return tuple(l)


def valtozo_indexek(fa) -> set:
    return {n[1] for _, n in utak(fa) if n[0] in ("z", "u")}


def egyszerusit(fa):
    """Állandó részfák összevonása és a semleges tagok (0 + x, 1·x, x/1) elhagyása."""
    if fa[0] in ("z", "u", "c"):
        return fa
    gy = [egyszerusit(x) for x in fa[1:]]
    if all(x[0] == "c" for x in gy):
        with np.errstate(all="ignore"):
            v = float(ert((fa[0], *gy), [], []))
        if np.isfinite(v):
            return ("c", v)
    op = fa[0]
    if op == "+" and gy[0] == gy[1]:
        return ("*", ("c", 2.0), gy[0])
    if op == "-" and gy[0] == gy[1]:
        return ("c", 0.0)
    if op in ("+", "-") and gy[1][0] == "c" and gy[1][1] < 0:          # x − (−c) → x + c
        return ("-" if op == "+" else "+", gy[0], ("c", -gy[1][1]))
    if op in ("+", "-") and gy[1] == ("c", 0.0):
        return gy[0]
    if op == "+" and gy[0] == ("c", 0.0):
        return gy[1]
    if op == "*" and gy[1] == ("c", 1.0):
        return gy[0]
    if op == "*" and gy[0] == ("c", 1.0):
        return gy[1]
    if op == "/" and gy[1] == ("c", 1.0):
        return gy[0]
    return (op, *gy)


# ---------------------------------------------------------------------- lineáris skálázás, fitnesz
def skala(g, y, w):
    """y ≈ a + b·g súlyozott legkisebb négyzetekkel (w összege 1). Visszaad: (a, b, súlyozott MSE) vagy None."""
    g = np.broadcast_to(np.asarray(g, float), y.shape)
    if not np.all(np.isfinite(g)) or np.max(np.abs(g)) > 1e10:
        return None
    gm, ym = float(w @ g), float(w @ y)
    dg = g - gm
    vg = float(w @ (dg * dg))
    b = 0.0 if vg < 1e-12 * (1.0 + gm * gm) else float(w @ (dg * (y - ym))) / vg
    a = ym - b * gm
    e = y - a - b * g
    return a, b, float(w @ (e * e))


# ---------------------------------------------------------------------- genetikus programozás
def _terminalis(rng, k):
    r = rng.random()
    if r < 0.55:
        return ("z", int(rng.integers(k)))
    if r < 0.7:
        return ("u", int(rng.integers(k)))
    return ("c", float(np.round(rng.uniform(-2.0, 2.0), 2)))


def _veletlen(rng, mely, k, teljes):
    if mely <= 1 or (not teljes and rng.random() < 0.3):
        return _terminalis(rng, k)
    if rng.random() < 0.75:
        return (BIN[int(rng.integers(len(BIN)))], _veletlen(rng, mely - 1, k, teljes), _veletlen(rng, mely - 1, k, teljes))
    return (UN[int(rng.integers(len(UN)))], _veletlen(rng, mely - 1, k, teljes))


def taylor_fa(k: int, egyutthatok: Sequence[float], vc_i: int = 0):
    """A log-lineáris (Taylor-) alak fája: z_vc + c_1·z_1 + … (a vc együtthatóját a lineáris skálázás b-je hordozza;
    egyutthatok[i] a z_i együtthatója a z_vc-éhez viszonyítva)."""
    fa = ("z", vc_i)
    for i in range(k):
        if i != vc_i:
            fa = ("+", fa, ("*", ("c", float(egyutthatok[i])), ("z", i)))
    return fa


def _csomopont(rng, fa, belso_elony=0.9):
    lista = _utlista(fa)
    belso = [x for x in lista if x[1][0] in ARITAS]
    if belso and rng.random() < belso_elony:
        return belso[int(rng.integers(len(belso)))]
    return lista[int(rng.integers(len(lista)))]


def _mutal_pont(rng, fa, k):
    ut, n = _csomopont(rng, fa, 0.5)
    if n[0] in BIN:
        uj = (BIN[int(rng.integers(len(BIN)))], *n[1:])
    elif n[0] in UN:
        uj = (UN[int(rng.integers(len(UN)))], n[1])
    else:
        uj = _terminalis(rng, k)
    return csere(fa, ut, uj)


def _mutal_allando(rng, fa):
    c = [u for u, n in utak(fa) if n[0] == "c"]
    if not c:
        return fa
    ut = c[int(rng.integers(len(c)))]
    v = dict(utak(fa))[ut][1]
    return csere(fa, ut, ("c", float(v * rng.normal(1.0, 0.2) + rng.normal(0.0, 0.1))))


def gp_keres(Z, U, y, w, rng, kezdo=(), nepesseg=NEPESSEG, generaciok=None, turelem=TURELEM,
             idokorlat=IDOKORLAT) -> Dict[int, Tuple[float, tuple]]:
    """Genetikus programozás a betanító pontokon. Visszaad: {méret: (normált MSE, fa)} – a hírességek csarnoka."""
    k = len(Z)
    vy = float(w @ (y - w @ y) ** 2) or 1.0
    memo: Dict[tuple, Tuple[float, float]] = {}

    def fit(fa):
        r = memo.get(fa)
        if r is None:
            with np.errstate(all="ignore"):
                s = skala(ert(fa, Z, U), y, w)
            nm = np.inf if s is None else s[2] / vy
            r = (nm + LAMBDA * meret(fa), nm)
            memo[fa] = r
        return r

    generaciok = GENERACIOK if generaciok is None else generaciok
    m_lo, m_hi = KEZDO_MELYSEG
    pop = [f for f in kezdo]
    i = 0
    while len(pop) < nepesseg:                        # „ramped half-and-half”: mélység m_lo–m_hi, felváltva teljes/növesztett
        pop.append(_veletlen(rng, m_lo + (i // 2) % (m_hi - m_lo + 1), k, teljes=bool(i % 2)))
        i += 1
    hof: Dict[int, Tuple[float, tuple]] = {}
    legjobb, nincs_javulas, t0 = np.inf, 0, time.perf_counter()
    for gen in range(generaciok):
        f = np.array([fit(x)[0] for x in pop])
        if gen % 5 == 4:                              # memetikus lépés: a legjobb 5 egyed állandói finomhangolva
            for j in np.argsort(f)[:5]:
                if not np.isfinite(f[j]) or not _allando_utak(pop[j]):
                    continue
                r = finomhangol(pop[j], Z, U, y, w)
                if r is not None and fit(r[0])[0] < f[j]:
                    pop[j] = r[0]
                    f[j] = fit(r[0])[0]
        for x in pop:
            nm = memo[x][1]
            m = meret(x)
            if np.isfinite(nm) and (m not in hof or nm < hof[m][0]):
                hof[m] = (nm, x)
        b = float(np.min(f))
        nincs_javulas = 0 if b < legjobb - 1e-9 else nincs_javulas + 1
        legjobb = min(legjobb, b)
        if nincs_javulas >= turelem or time.perf_counter() - t0 > idokorlat:
            break
        rend = np.argsort(f)
        uj = [pop[rend[0]], pop[rend[1]]]                # elitizmus (2)

        def verseny():
            j = rng.integers(len(pop), size=5)
            return pop[int(j[np.argmin(f[j])])]
        while len(uj) < nepesseg:
            r = rng.random()
            szulo = verseny()
            if r < 0.80:
                ut, _ = _csomopont(rng, szulo)
                _, resz = _csomopont(rng, verseny())
                gy = csere(szulo, ut, resz)
            elif r < 0.88:
                ut, _ = _csomopont(rng, szulo, 0.5)
                gy = csere(szulo, ut, _veletlen(rng, 3, k, teljes=False))
            elif r < 0.93:
                gy = _mutal_pont(rng, szulo, k)
            elif r < 0.97:
                _, gy = _csomopont(rng, szulo, 0.5)      # hoist: egy részfa lesz az egész (bloat ellen)
            else:
                gy = _mutal_allando(rng, szulo)
            if meret(gy) > MAX_MERET or melyseg(gy) > MAX_MELYSEG:
                gy = szulo
            uj.append(gy)
        pop = uj
    return hof


def pareto(hof) -> List[tuple]:
    """A méret szerint növekvő front: csak az előzőnél kisebb hibájú képletek."""
    ki, b = [], np.inf
    for m in sorted(hof):
        nm, fa = hof[m]
        if nm < b * (1 - 1e-3):
            ki.append(fa)
            b = nm
    return ki


# ---------------------------------------------------------------------- állandók finomhangolása
def _allando_utak(fa):
    return [u for u, n in utak(fa) if n[0] == "c"]


def _behelyettesit(fa, ut_lista, ertekek):
    for u, v in zip(ut_lista, ertekek):
        fa = csere(fa, u, ("c", float(v)))
    return fa


def finomhangol(fa, Z, U, y, w):
    """A fa számállandói + a skálázás (a, b) legkisebb négyzetekkel. Visszaad: (fa, a, b) vagy None (nem értelmezett)."""
    from scipy.optimize import least_squares
    with np.errstate(all="ignore"):
        s0 = skala(ert(fa, Z, U), y, w)
    if s0 is None:
        return None
    a0, b0, mse0 = s0
    ut = _allando_utak(fa)
    if not ut or len(ut) + 2 >= len(y):
        return fa, a0, b0
    sw = np.sqrt(w)
    c0 = [dict(utak(fa))[u][1] for u in ut]

    def res(p):
        f2 = _behelyettesit(fa, ut, p[2:])
        with np.errstate(all="ignore"):
            g = np.broadcast_to(np.asarray(ert(f2, Z, U), float), y.shape)
            r = sw * (y - p[0] - p[1] * g)
        return np.where(np.isfinite(r), r, 1e3)

    try:
        sol = least_squares(res, np.array([a0, b0, *c0], float), method="trf", max_nfev=100 * (len(ut) + 2))
    except Exception:
        return fa, a0, b0
    f2 = _behelyettesit(fa, ut, sol.x[2:])
    with np.errstate(all="ignore"):
        s1 = skala(ert(f2, Z, U), y, w)          # a skálázás az új állandókkal újra zárt alakban (pontos optimum)
    if s1 is None or not s1[2] < mse0:
        return fa, a0, b0
    return f2, s1[0], s1[1]


# ---------------------------------------------------------------------- hihetőség
def hiheto(fa, a, b, doboz_ln: Sequence[Tuple[float, float]], kozep_ln, y, vc_index: int, n: int = 400, seed: int = 0):
    """Fizikailag hihető-e a képlet a pontok dobozában: véges, nem „robban el” (ln T a mért tartománytól legfeljebb
    ±3-mal – kb. 20-szoros – tér el), és T a vc-vel legfeljebb a doboz 5%-án nő. Visszaad: (bool, ok)."""
    rng = np.random.default_rng(seed)
    L = np.array([rng.uniform(lo, hi, n) for lo, hi in doboz_ln])
    def lnT(Lm):
        Z = [Lm[i] - kozep_ln[i] for i in range(len(Lm))]
        U = [np.exp(z) for z in Z]
        with np.errstate(all="ignore"):
            return a + b * np.broadcast_to(np.asarray(ert(fa, Z, U), float), (n,))
    l1 = lnT(L)
    if not np.all(np.isfinite(l1)):
        return False, "a pontok tartományának egy részén nem értelmezett"
    if np.any(l1 < np.min(y) - 3.0) or np.any(l1 > np.max(y) + 3.0):
        return False, "a pontok tartományán belül irreális éltartamot ad"
    L2 = L.copy()
    L2[vc_index] += np.log(1.01)
    l2 = lnT(L2)
    if np.mean(l2 > l1 + 1e-12) > 0.05:
        return False, "az éltartam a vágósebességgel nő a tartomány egy részén"
    if np.mean(l2 < l1 - 1e-12) < 0.5:
        return False, "az éltartam nem csökken a vágósebességgel"
    return True, ""


# ---------------------------------------------------------------------- megjelenítés
def _szam(v, jegy=4, tizedesvesszo=True):
    s = f"{v:.{jegy}g}"
    if "e" in s:
        m, k = s.split("e")
        s = f"{m}·10^{int(k)}"
    return s.replace(".", ",") if tizedesvesszo else s


def _program(fa, nevek, kozep) -> str:
    """A képlet program-alakja (teljesen zárójelezve, a biztonságos értelmezőnek)."""
    op = fa[0]
    if op == "z":
        return f"log({nevek[fa[1]]}/{kozep[fa[1]]:.10g})"
    if op == "u":
        return f"({nevek[fa[1]]}/{kozep[fa[1]]:.10g})"
    if op == "c":
        return f"({fa[1]:.10g})"
    a = _program(fa[1], nevek, kozep)
    if op == "sq":
        return f"({a})**2"
    if op in ("exp", "log"):
        return f"{op}({a})"
    return f"({a} {op} {_program(fa[2], nevek, kozep)})"


def _szep(fa, nevek, kozep):
    """Ember által olvasható alak: (szöveg, precedencia)."""
    op = fa[0]
    if op == "z":
        return f"ln({nevek[fa[1]]}/{_szam(kozep[fa[1]], 3)})", 4
    if op == "u":
        return f"({nevek[fa[1]]}/{_szam(kozep[fa[1]], 3)})", 4
    if op == "c":
        return (_szam(fa[1]), 4) if fa[1] >= 0 else ("−" + _szam(-fa[1]), 0)
    a, pa = _szep(fa[1], nevek, kozep)
    if op == "sq":
        return (f"{a}²" if pa >= 4 and fa[1][0] in ("u", "c") else f"({a})²"), 4
    if op == "exp":
        return f"exp({a})", 4
    if op == "log":
        return f"ln({a})", 4
    b, pb = _szep(fa[2], nevek, kozep)
    if op in ("+", "-"):
        a = a if pa >= 1 else f"({a})"
        b = b if pb >= (1 if op == "+" else 2) else f"({b})"
        return f"{a} {'+' if op == '+' else '−'} {b}", 1
    if op == "*" and fa[2][0] == "c" and fa[1][0] != "c":       # a szám elöl: 1,75·(vc/251)
        (a, pa), (b, pb) = (b, pb), (a, pa)
    a = a if pa >= 2 else f"({a})"
    b = b if pb >= (2 if op == "*" else 3) else f"({b})"
    return f"{a}{'·' if op == '*' else '/'}{b}", 2


_TEX_NEV = {"vc": "v_c", "ap": "a_p", "fz": "f_z", "ae": "a_e"}


def _texszam(v, jegy=4):
    """Szám LaTeX-ben tizedesvesszővel ({,}) és 10-hatvánnyal."""
    s = f"{v:.{jegy}g}"
    if "e" in s:
        m, k = s.split("e")
        s = f"{m}\\cdot 10^{{{int(k)}}}"
    return s.replace(".", "{,}")


def _tex(fa, nevek, kozep):
    op = fa[0]
    tn = lambda i: _TEX_NEV.get(nevek[i], nevek[i] if len(nevek[i]) == 1 else r"\mathrm{" + nevek[i] + "}")
    if op == "z":
        return rf"\ln\frac{{{tn(fa[1])}}}{{{_texszam(kozep[fa[1]], 3)}}}", 4
    if op == "u":
        return rf"\frac{{{tn(fa[1])}}}{{{_texszam(kozep[fa[1]], 3)}}}", 4
    if op == "c":
        s = _texszam(abs(fa[1]))
        return (s, 4) if fa[1] >= 0 else ("-" + s, 0)
    a, pa = _tex(fa[1], nevek, kozep)
    if op == "sq":
        return (f"{a}^2" if pa >= 4 and not a.startswith(r"\ln") and not a.startswith(r"\frac") else
                rf"\left({a}\right)^2"), 4
    if op == "exp":
        return rf"e^{{{a}}}", 4
    if op == "log":
        return rf"\ln\left({a}\right)", 4
    b, pb = _tex(fa[2], nevek, kozep)
    if op == "/":
        return rf"\frac{{{a}}}{{{b}}}", 4
    if op in ("+", "-"):
        a = a if pa >= 1 else rf"\left({a}\right)"
        b = b if pb >= (1 if op == "+" else 2) else rf"\left({b}\right)"
        return f"{a} {op} {b}", 1
    a = a if pa >= 2 else rf"\left({a}\right)"
    b = b if pb >= 2 else rf"\left({b}\right)"
    return rf"{a} \cdot {b}", 2


def kepletszovegek(fa, a, b, nevek, kozep) -> Dict[str, str]:
    """A teljes ln T = a + b·g képlet: program-alak (T = exp(…)), olvasható és LaTeX-alak."""
    g_p = _program(fa, nevek, kozep)
    program = f"T = exp(({a:.10g}) + ({b:.10g})*{g_p})"
    g_s, pg = _szep(fa, nevek, kozep)
    g_s = g_s if pg >= 2 else f"({g_s})"
    jel = "+" if b >= 0 else "−"
    szep = f"ln T = {_szam(a)} {jel} {_szam(abs(b))}·{g_s}"
    g_t, pt = _tex(fa, nevek, kozep)
    g_t = g_t if pt >= 2 else rf"\left({g_t}\right)"
    latex = rf"\ln T = {_texszam(a)} {'+' if b >= 0 else '-'} {_texszam(abs(b))} \cdot {g_t}"
    return {"program": program, "szep": szep, "latex": latex}




# ---------------------------------------------------------------------- validáció zajjal (javaslat 5)
# La Cava et al. (2021): a zaj a célváltozó jelének RMS-értékével arányos fehér Gauss-zaj (PDF 21. o.:
# y_zaj = y + ε, ε ~ N(0, γ·√(Σy²/N))), a szintek γ = 0; 0,001; 0,01; 0,1 (PDF 5. o., 2. táblázat). „Szimbolikus megoldás”
# (PDF 8. o., Definition 4.1): a talált modell a valóditól legfeljebb egy additív állandóban (vagy szorzóban) tér el.
# Itt a célváltozó ln T; az additív állandó ln T-ben = szorzó T-ben. Numerikus kritérium (SAJÁT): a különbség szórása a
# pontok dobozában vett mintán ≤ VISSZAFEJT_TOL.
ZAJSZINTEK = (0.0, 0.001, 0.01, 0.1)
VISSZAFEJT_TOL = 0.02


def zajos_cel(y_igaz: np.ndarray, gamma: float, rng) -> np.ndarray:
    y = np.asarray(y_igaz, float)
    return y + rng.normal(0.0, gamma * float(np.sqrt(np.mean(y ** 2))), y.shape) if gamma > 0 else y.copy()


def visszafejtett(modell, igaz_lnT, minta: Dict[str, np.ndarray], tol: float = VISSZAFEJT_TOL) -> bool:
    """Igaz, ha a modell ln T-je a mintapontokban a valóditól legfeljebb egy additív állandóban tér el (Definition 4.1)."""
    with np.errstate(all="ignore"):
        d = np.asarray(modell.lnT(minta), float) - np.asarray(igaz_lnT(minta), float)
    return bool(np.all(np.isfinite(d)) and float(np.std(d)) <= tol)


# ---------------------------------------------------------------------- a modell
class SzimbolikusModell(KepletModell):
    """A szimbolikus regresszió eredménye: ugyanaz, mint egy „Saját képlet” (a program-alak a biztonságos értelmezőn
    át értékelődik ki), plusz állandó predikciós szórás (a keresztvalidált hiba RMSE-je)."""
    tipus = "szimbolikus regresszió (pontokból)"
    allando_szoras = True              # σ(ln T) helyfüggetlen → a „javasolt következő próba” itt nem értelmes

    def __init__(self, szovegek: Dict[str, str], nevek: Sequence[str], s: Optional[float], meret_: int, n_pont: int):
        super().__init__(szovegek["program"], tuple(nevek))
        self.szovegek, self.s, self.meret, self.n_pont = szovegek, s, meret_, n_pont
        self.log_konvex, self.loglin = False, None
        self.leiras = (f"szimbolikus regresszió, {n_pont} pontból: {szovegek['szep']}"
                       + (f"; s(ln T) = {_szam(s, 3)} (keresztvalidált)" if s else ""))

    def lnT_szoras(self, v):
        if self.s is None:
            return None
        alak = np.broadcast(*[np.asarray(v[k], float) for k in self.valtozok]).shape if self.valtozok else ()
        return np.full(alak, self.s)


@dataclass
class SzimbolikusEredmeny:
    modell: SzimbolikusModell
    fa: tuple
    a: float
    b: float
    hajtas: np.ndarray                           # a pontok hajtás-sorszáma (0 … K_HAJTAS − 1)
    cv_maradek: np.ndarray                       # a választott bonyolultság kereszt-validált maradéka (ln T) pontonként
    hiba_gorbe: Dict[int, Tuple[float, float]]  # méret → (CV-MSE, standard hiba)
    meret_valasztott: int
    jeloltek: List[Dict] = field(default_factory=list)
    taylor_nyert: bool = False
    stabilitas: Optional[Dict] = None            # több seeddel futtatva ugyanaz (egyenértékű) képlet jött-e ki (javaslat 3)


def hajtasok(lnT, k=None) -> np.ndarray:
    """A pontok hajtás-sorszáma: ln T szerint rendezve körbe osztva (rétegezett, determinisztikus)."""
    k = k or K_HAJTAS
    h = np.empty(len(lnT), int)
    h[np.argsort(lnT, kind="stable")] = np.arange(len(lnT)) % k
    return h


class _Adat:
    """A terminálisok (z, u) a megadott pontokra."""

    def __init__(self, lnX, kozep_ln, lnT, w, idx=None):
        idx = np.arange(len(lnT)) if idx is None else idx
        self.Z = [lnX[idx, i] - kozep_ln[i] for i in range(lnX.shape[1])]
        self.U = [np.exp(z) for z in self.Z]
        self.y = lnT[idx]
        self.w = w[idx] / w[idx].sum()

    def josol(self, fa, a, b):
        with np.errstate(all="ignore"):
            return a + b * np.broadcast_to(np.asarray(ert(fa, self.Z, self.U), float), self.y.shape)


def _front(adat: _Adat, k, doboz_ln, kozep_ln, y_teljes, vc_i, seed) -> List[Dict]:
    """Egy genetikus programozási futás a megadott pontokon → a front (és a Taylor-alak) képletei finomhangolt
    állandókkal, hihetőségi jelzéssel és a betanító hibával."""
    X = np.column_stack([np.ones(len(adat.y)), *adat.Z])
    sw = np.sqrt(adat.w)
    beta = np.linalg.lstsq(X * sw[:, None], adat.y * sw, rcond=None)[0]
    bvc = beta[1 + vc_i] if abs(beta[1 + vc_i]) > 1e-9 else 1.0
    taylor = taylor_fa(k, [beta[1 + i] / bvc for i in range(k)], vc_i)
    hof = gp_keres(adat.Z, adat.U, adat.y, adat.w, np.random.default_rng(seed), kezdo=(taylor, ("z", vc_i)))
    ki, lattam = [], set()
    t_egysz = egyszerusit(taylor)
    for fa0 in pareto(hof) + [taylor]:
        fa1 = egyszerusit(fa0)
        if fa1 in lattam or fa1[0] == "c":
            continue
        lattam.add(fa1)
        r = finomhangol(fa1, adat.Z, adat.U, adat.y, adat.w)
        if r is None:
            continue
        fa = egyszerusit(r[0])
        s = skala(adat.josol(fa, 0.0, 1.0), adat.y, adat.w)
        if s is None:
            continue
        a, b, mse = s
        ok, miert = hiheto(fa, a, b, doboz_ln, kozep_ln, y_teljes, vc_i, seed=seed)
        ki.append({"fa": fa, "a": a, "b": b, "meret": meret(fa), "mse_tanito": mse, "hiheto": ok, "ok": miert,
                   "taylor": fa1 == t_egysz})
    return ki


def _legjobb_meretig(jeloltek, s):
    """A legfeljebb s méretű, hihető képletek közül a betanító pontokon legjobb (a front szerint ez a legnagyobb ≤ s)."""
    jok = [j for j in jeloltek if j["hiheto"] and j["meret"] <= s]
    return min(jok, key=lambda j: j["mse_tanito"]) if jok else None


def alak(fa) -> tuple:
    """A képlet szerkezete a számállandók nélkül (két képlet „azonos alakú”, ha csak az állandóik különböznek)."""
    if fa[0] == "c":
        return ("c",)
    if fa[0] in ("z", "u"):
        return fa
    return (fa[0], *[alak(x) for x in fa[1:]])


def _josol_ln(j: Dict, L: np.ndarray, kozep_ln) -> np.ndarray:
    """Egy jelölt képlet ln T-előrejelzése tetszőleges pontokban (L: a változók logaritmusa, soronként egy pont)."""
    Z = [L[:, i] - kozep_ln[i] for i in range(L.shape[1])]
    U = [np.exp(z) for z in Z]
    with np.errstate(all="ignore"):
        return j["a"] + j["b"] * np.broadcast_to(np.asarray(ert(j["fa"], Z, U), float), (L.shape[0],))


# Stabilitás (javaslat 3, 2026-11-12): a genetikus programozás véletlenszerű keresés, „a viselkedése futásról futásra
# változik” (Poli–Langdon–McPhee 2008, 97. o.) – ezért az összes ponton futó keresést több seeddel megismételjük, és
# megnézzük, ugyanazt (vagy egyenértékű) képletet adja-e a választott méretnél. Egyenértékű: a két képlet ln T-előrejelzése
# a pontokban és a pontok dobozában vett mintán RMS-ben legfeljebb STAB_TOL_ARANY·s(ln T)-vel tér el (a kereszt-validált
# hiba negyede – a mérési zajnál jóval kisebb; SAJÁT KÜSZÖB). Stabil, ha a futások legalább STABIL_ARANY része egyezik.
STABILITAS_FUTAS = 5
STAB_TOL_ARANY = 0.25
STABIL_ARANY = 0.8


def _stabilitas(val, s_val, adat, k, doboz_ln, kozep_ln, lnT, lnX, vc_i, seed, futasok, s_ln, nevek, kozep):
    rng = np.random.default_rng(seed + 7)
    L = np.vstack([lnX, rng.uniform([d[0] for d in doboz_ln], [d[1] for d in doboz_ln], (400, k))])
    tol = max(STAB_TOL_ARANY * s_ln, 0.01)
    alap = _josol_ln(val, L, kozep_ln)
    ki = {"futasok": futasok, "egyezo": 1, "azonos_alak": 1, "tures": tol,
          "kepletek": [kepletszovegek(val["fa"], val["a"], val["b"], nevek, kozep)["szep"]]}
    for i in range(1, futasok):
        j = _legjobb_meretig(_front(adat, k, doboz_ln, kozep_ln, lnT, vc_i, seed + 1000 * i), s_val)
        if j is None:
            ki["kepletek"].append("– (nem talált hihető képletet)")
            continue
        ki["kepletek"].append(kepletszovegek(j["fa"], j["a"], j["b"], nevek, kozep)["szep"])
        d = _josol_ln(j, L, kozep_ln) - alap
        if np.all(np.isfinite(d)) and float(np.sqrt(np.mean(d ** 2))) <= tol:
            ki["egyezo"] += 1
        if alak(egyszerusit(j["fa"])) == alak(egyszerusit(val["fa"])):
            ki["azonos_alak"] += 1
    ki["stabil"] = ki["egyezo"] >= STABIL_ARANY * futasok
    return ki


def illeszt(lnT, lnX: np.ndarray, nevek: Sequence[str], suly=None, seed: int = 0,
            stabilitas: int = STABILITAS_FUTAS, fo: str = "vc") -> SzimbolikusEredmeny:
    """Szimbolikus regresszió. A rangsor a KERESZTVALIDÁLT hiba (K_HAJTAS-szoros; a teljes képletkeresés minden hajtásban
    újrafut, a kihagyott pontok sem a keresésben, sem az állandók illesztésében nem vesznek részt) a képlet bonyolultsága
    (mérete) szerint; az egy-standard-hiba szabállyal választott mérethez az összes ponton futó keresés legjobb képlete
    tartozik. `stabilitas` > 1: az összes ponton futó keresés ennyi különböző seeddel (stabilitásvizsgálat)."""
    lnT = np.asarray(lnT, float)
    n, k = lnX.shape
    if n < SZ_MIN_PONT:
        raise ValueError(f"A szimbolikus regresszióhoz legalább {SZ_MIN_PONT} érvényes pont kell (most {n}).")
    nevek = list(nevek)
    w = np.ones(n) if suly is None else np.asarray(suly, float)
    kozep = [float(f"{np.exp(np.mean(lnX[:, i])):.3g}") for i in range(k)]
    kozep_ln = np.log(kozep)
    vc_i = nevek.index(fo) if fo in nevek else 0           # a fő változó (D4; alapból vc) – a Taylor-fa és a hihetőség
    doboz_ln = [(float(np.min(lnX[:, i])), float(np.max(lnX[:, i]))) for i in range(k)]
    h = hajtasok(lnT)
    meretek = range(1, MAX_MERET + 1)
    maradek = {s: np.full(n, np.nan) for s in meretek}
    for f in range(K_HAJTAS):
        tan, ki = np.where(h != f)[0], np.where(h == f)[0]
        jel = _front(_Adat(lnX, kozep_ln, lnT, w, tan), k, doboz_ln, kozep_ln, lnT, vc_i, seed + 101 * (f + 1))
        teszt = _Adat(lnX, kozep_ln, lnT, w, ki)
        for s in meretek:
            j = _legjobb_meretig(jel, s)
            if j is not None:
                maradek[s][ki] = teszt.y - teszt.josol(j["fa"], j["a"], j["b"])
    # a hibagörbe: méretenként a SÚLYOZOTT CV-MSE (S6) és standard hibája a hajtásonkénti hibákból (ESL 244. o.; CLAUDE.md
    # X2b, 2026-11-17 – korábban pontonként: std(e²)/√n)
    from .valasztas import hajtas_mse
    gorbe = {}
    for s in meretek:
        e = maradek[s]
        if np.all(np.isfinite(e)):
            gorbe[s] = hajtas_mse(e, w, h)
    vegso = _front(_Adat(lnX, kozep_ln, lnT, w), k, doboz_ln, kozep_ln, lnT, vc_i, seed)
    if not gorbe or not any(j["hiheto"] for j in vegso):
        raise ValueError("A szimbolikus regresszió nem talált fizikailag hihető képletet ezekre a pontokra – használd "
                         "az alapmódot (modellillesztés).")
    s_min = min(gorbe, key=lambda s: gorbe[s][0])
    hatar = gorbe[s_min][0] + gorbe[s_min][1]
    s_val = min(s for s in gorbe if gorbe[s][0] <= hatar)              # egy-standard-hiba szabály
    val = _legjobb_meretig(vegso, s_val) or min((j for j in vegso if j["hiheto"]), key=lambda j: j["meret"])
    for j in vegso:
        j["cv_mse"] = gorbe.get(j["meret"], (np.nan, np.nan))[0]
        j["tanito_rmse"] = float(np.sqrt(j["mse_tanito"]))
        j["szovegek"] = kepletszovegek(j["fa"], j["a"], j["b"], nevek, kozep)
        j["valasztott"] = j is val
    e = maradek[s_val]
    s_ln = float(np.sqrt(gorbe[s_val][0]))            # a választott méret súlyozott CV-RMSE-je (S6)
    hasznalt = sorted(valtozo_indexek(val["fa"]))
    mod = SzimbolikusModell(val["szovegek"], [nevek[i] for i in hasznalt], s_ln, val["meret"], n)
    stab = None
    if stabilitas and stabilitas > 1:
        stab = _stabilitas(val, s_val, _Adat(lnX, kozep_ln, lnT, w), k, doboz_ln, kozep_ln, lnT, lnX, vc_i, seed,
                           int(stabilitas), s_ln, nevek, kozep)
    return SzimbolikusEredmeny(mod, val["fa"], val["a"], val["b"], h, e, gorbe, s_val, vegso,
                               taylor_nyert=bool(val["taylor"]), stabilitas=stab)
