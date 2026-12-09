"""Log-térbeli egzakt (konvex) referencia a hatványfüggvényes modellekhez (B4 – „ground truth”).

Ha az éltartam kiterjesztett (vagy egyszerű) Taylor-egyenlet, az erő Kienzle- vagy hatványalakú, az érdesség
geometriai vagy hatványalakú, és a korlátok téglalap alakúak (ill. a mérési burok lapjai), akkor x = (ln vc, ln f)
változókban:
    t_L = π·D·L/(1000·vc·f) = c·exp(−x1 − x2),     1/T = exp((x1 + yv·x2)/m + c'),
    K = K_M(t_L + t_mell) + (K_M·t_cs + K_S)·t_L/T,   t_d = t_L + t_mell + t_cs·t_L/T
affin függvények exponenciálisainak pozitív súlyú összege → KONVEX (geometriai programozás, Boyd et al. 2007);
minden korlát monom (kihasználtság = c·exp(a·x)), tehát ln(kihasználtság) ≤ 0 affin, a burok-korlát a log-térben
eleve affin lapokból áll. Konvex feladat helyi optimuma globális → SLSQP log-változókban (néhány kezdőpontból, a
konvergencia ellenőrzésére) a globális optimumot adja. Többfogásnál rögzített fogástervvel a feladat szakaszonként
szétesik, és minden szakasz ugyanilyen alakú (posinomok összege).

A Colding-egyenlet NEM posinom (ln T a he-ben másodfokú, a nevező is X-függő) → erre nincs egzakt log-konvex út
(ValueError); ott a referencia a sűrű rács és a scipy differential_evolution.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from .folyamat import ertekel, keresesi_hatarok, pont_eredmeny
from .modellek import (GeometriaiRa, HatvanyEroModell, HatvanyRa, IllesztettRa, KienzleModell, TaylorModell)


def ellenoriz(szerszam):
    """ValueError, ha a szerszám modelljei nem hatványfüggvényesek (a log-konvexitás nem garantált)."""
    if not isinstance(szerszam.eltartam, TaylorModell):
        raise ValueError(f"Az egzakt log-konvex megoldás csak Taylor-típusú éltartam-modellre érvényes "
                         f"({getattr(szerszam.eltartam, 'tipus', '?')} nem posinom) – referencia: rács + DE.")
    if szerszam.ero is not None and not isinstance(szerszam.ero, (KienzleModell, HatvanyEroModell)):
        raise ValueError("Ismeretlen erőmodell – a log-konvexitás nem ellenőrizhető.")
    if szerszam.ra is not None and not isinstance(szerszam.ra, (GeometriaiRa, IllesztettRa, HatvanyRa)):
        raise ValueError("Ismeretlen érdességmodell – a log-konvexitás nem ellenőrizhető.")


def _g(kh: dict, vc=None, f=None, fe=None, szerszam=None):
    """A korlátok SLSQP-alakban (≥ 0 megengedett): monomoknál −ln(kihasználtság). A burok-korlát (a lapok maximuma,
    nem sima) helyett a burok minden lapja külön affin korlát: ln(1 + margó) − (n·x + b) ≥ 0."""
    g = [-np.log(max(float(v), 1e-300)) for k, v in kh.items() if k != "burok"]
    if "burok" in kh:
        lapok = szerszam.eltartam.burok.lapok(vc=vc, f=f, ap=fe.ap)
        g += list(np.log1p(fe.burok_margo) - np.asarray(lapok, dtype=float).ravel())
    return np.array(g)


def _mag(cel_fv, korlat_fv, lo, hi, kezdopontok=5):
    """Konvex feladat SLSQP-vel a log-dobozban, több kezdőpontból. Visszaad: (x, cel, kiértékelések) vagy None."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if np.any(lo > hi):
        return None
    # kezdőpontok: a közép és a (0,2; 0,8) sarkok – bármely változószámra [javítva, 2026-11-12: korábban fixen kétdimenziós
    # sarokpontok voltak, 3 döntési változónál alakhibát adott volna]
    from itertools import product
    starts = [0.5 * (lo + hi)] + [lo + (hi - lo) * np.array(p)
                                  for p in product((0.2, 0.8), repeat=len(lo))][:kezdopontok - 1]
    hivas = [0]

    def J(x):
        hivas[0] += 1
        return cel_fv(x)

    legjobb = None
    for x0 in starts:
        r = minimize(J, x0, method="SLSQP", bounds=list(zip(lo, hi)),
                     constraints=[{"type": "ineq", "fun": korlat_fv}], options={"ftol": 1e-14, "maxiter": 1000})
        if not np.all(korlat_fv(r.x) >= -1e-9):
            continue
        if legjobb is None or r.fun < legjobb[1]:
            legjobb = (r.x, float(r.fun))
    return None if legjobb is None else (legjobb[0], legjobb[1], hivas[0])


def log_konvex(feladat, szerszam, gep, gazd, cel: str = "K", kezdopontok: int = 5):
    """Egy fogás: a globális optimum (a rácskereséssel azonos kimenet + kiertekelesek, ido, modszer='egzakt'),
    vagy None, ha nincs megengedett pont."""
    ellenoriz(szerszam)
    t0 = time.perf_counter()
    vc_lo, vc_hi, f_lo, f_hi = keresesi_hatarok(feladat, szerszam, gep)
    if vc_lo > vc_hi or f_lo > f_hi:
        return None
    e = lambda x: ertekel(np.exp(x[0]), np.exp(x[1]), feladat, szerszam, gep, gazd)
    r = _mag(lambda x: float(e(x)[cel]),
             lambda x: _g(e(x)["kihasznaltsag"], np.exp(x[0]), np.exp(x[1]), feladat, szerszam),
             np.log([vc_lo, f_lo]), np.log([vc_hi, f_hi]), kezdopontok)
    if r is None:
        return None
    x, _, n = r
    ki = pont_eredmeny(float(np.exp(x[0])), float(np.exp(x[1])), feladat, szerszam, gep, gazd, cel)
    ki.update(modszer="egzakt", kiertekelesek=n, ido=time.perf_counter() - t0)
    return ki


def szakasz_optimum(s, feladat, gep, gazd, cel: str = "K", kezdopontok: int = 5):
    """Egy többfogásos szakasz (azonos vc, f minden fogásában) egzakt optimuma: ((vc, f) vagy None, kiértékelések).
    A szakasz hozzájárulása a célfüggvényhez posinomok összege, a korlátok minden fogásra monomok → konvex."""
    from .tobbfogas import _szakasz_hatarok
    ellenoriz(s.szerszam)
    h = _szakasz_hatarok(s, feladat, gep)
    fe_lista = s.feladatok(feladat)

    def ertekek(x):
        return [ertekel(np.exp(x[0]), np.exp(x[1]), fe, s.szerszam, gep, gazd) for fe in fe_lista]

    def J(x):
        ee = ertekek(x)
        t_L = sum(float(e["t_L"]) for e in ee)
        kopas = sum(float(e["t_L"] / e["T"]) for e in ee)
        return gazd.K_M * t_L + (gazd.K_M * gazd.t_cs + gazd.K_S) * kopas if cel == "K" else t_L + gazd.t_cs * kopas

    r = _mag(J, lambda x: np.concatenate([_g(e["kihasznaltsag"], np.exp(x[0]), np.exp(x[1]), fe, s.szerszam)
                                          for e, fe in zip(ertekek(x), fe_lista)]),
             np.log([h[0], h[2]]), np.log([h[1], h[3]]), kezdopontok)
    if r is None:
        return None, 0
    return (float(np.exp(r[0][0])), float(np.exp(r[0][1]))), r[2]


def log_konvex_tobbfogas(feladat, szerszam, gep, gazd, cel: str = "K", terv=None, kezdopontok: int = 5):
    """Többfogás rögzített fogástervvel (alapból a `fogastervek()` első, szabványos terve): szakaszonként egzakt.
    Visszaad: {'K', 't_d', 'pontok': [(vc, f) szakaszonként], 'fogasterv', 'kiertekelesek', 'ido'} vagy None."""
    from .tobbfogas import _szakaszok, fogastervek
    ellenoriz(szerszam)
    t0 = time.perf_counter()
    terv = terv or fogastervek(feladat, szerszam, szerszam)[0]
    pontok, n_ossz = [], 0
    for s in _szakaszok(feladat, terv, szerszam, szerszam):
        p, n = szakasz_optimum(s, feladat, gep, gazd, cel, kezdopontok)
        if p is None:
            return None
        pontok.append(p)
        n_ossz += n
    fogasok, t_L, kopas = [], 0.0, 0.0
    for s, (vc, f) in zip(_szakaszok(feladat, terv, szerszam, szerszam), pontok):
        for fe in s.feladatok(feladat):
            p = pont_eredmeny(vc, f, fe, s.szerszam, gep, gazd, cel)
            p.update(tipus=s.nev, D=fe.D, ap=fe.ap)
            fogasok.append(p)
            t_L, kopas = t_L + p["t_L"], kopas + p["t_L"] / p["T"]
    K = gazd.K_M * (t_L + gazd.t_mell) + (gazd.K_M * gazd.t_cs + gazd.K_S) * kopas
    t_d = t_L + gazd.t_mell + gazd.t_cs * kopas
    return {"K": K, "t_d": t_d, "cel": cel, "pontok": pontok, "fogasok": fogasok, "fogasterv": terv,
            "kiertekelesek": n_ossz, "ido": time.perf_counter() - t0, "modszer": "egzakt"}
