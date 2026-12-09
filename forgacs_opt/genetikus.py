"""Valós kódolású genetikus algoritmus (saját implementáció).

Felépítés:
    ga_minimalizal()  – általános mag: n változó, mindegyik a [0, 1] intervallumra normálva;
                        a kiértékelő függvény a célfüggvényt és a korlátsértés mértékét adja vissza.
    optimalizal_ga()  – egy fogásos esztergálás (vc, f), ugyanazzal a kimenettel, mint a rácskeresés.

Operátorok és források (a NYOMTATOTT oldalszámmal; CLAUDE.md X3, X11, Y2 – 2026-11-17):
    korlátkezelés  – Deb (2000) szabályai, 315. o.: megengedett jobb a nem megengedettnél; két megengedett közül
                     a kisebb célfüggvényű; két nem megengedett közül a kisebb korlátsértésű nyer; büntetőparaméter
                     nélkül (317. o.).
    szelekció      – versenyszelekció kettes tornával (Deb 2011, KanGAL Report 2011003, 2. o.).
    keresztezés    – szimulált bináris keresztezés (SBX), korlátos alak: Deb (2000), A. függelék, A.1–A.2 (335–336. o.);
                     EGYETLEN u és EGYETLEN β̄ mindkét utódhoz, β = 1 + 2·min[(x₁ − x_l), (x_u − x₂)]/(x₂ − x₁), x₁ < x₂
                     (a 336. o. „y⁽²⁾ − y⁽¹⁾” nevezője a rendezett szülők különbsége – értelmezés: sajat_dontesek_jegyzet S11);
                     változónként 0,5 valószínűséggel (Deb 2000, 336. o.). Az utódok értékét változónként 0,5
                     valószínűséggel felcseréljük (SAJÁT – S12).
    mutáció        – polinomiális mutáció, korlátos alak: Deb (2000), A.4 (336. o.), EGYETLEN δ = min[(x − x_l), (x_u − x)]/
                     (x_u − x_l); eredete: Deb–Goyal (1996), idézi Deb (2000), 336. o.
    elitizmus      – a legjobb egyedek változatlanul átkerülnek (Deb 2011, 3. o.); az elitek száma (2) SAJÁT (S14).
    beállítás      – legfeljebb 100 generáció, p_c = 0,9, η_c = 10, p_m = 1/n, η_m = 20: a Deb (2011) 9. oldali
                     példájában használt beállítás (p_m = 1/n: 2. o. is) – S13. Korai leállás 20·n javulás nélküli
                     generáció után (SAJÁT – S15).
    népesség       – N = max(100, 10·n) (V-2, 2026-11-19): a 100 a Deb (2011) 9. oldali példájáé; Deb (2000), 320. o.: a népesség
                     a feladat méretével nőjön, kísérleteiben N = 10·n. A két szabály kombinációja (max) SAJÁT – S56.
                     10 változóig N = 100 (a korábbi eredmények változatlanok).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .folyamat import ertekel, keresesi_hatarok, pont_eredmeny


@dataclass
class GABeallitas:
    nepesseg: Optional[int] = None   # None → max(100, 10·n) (Deb 2011, 9. o.; Deb 2000, 320. o.; S56) [50 ELAVULT, X11]
    generaciok: Optional[int] = 100  # legfeljebb ennyi generáció (Deb 2011, 9. o.); None → 100·n [korábbi alap]
    elit: int = 2
    tornameret: int = 2
    p_keresztezes: float = 0.9       # Deb (2011), 9. o.
    eta_c: float = 10.0              # SBX eloszlási index, Deb (2011), 9. o. [korábban 15 – ELAVULT, X3]
    eta_m: float = 20.0              # polinomiális mutáció eloszlási indexe, Deb (2011), 9. o.
    p_mutacio: Optional[float] = None   # változónkénti valószínűség; None → 1/n
    turelem: Optional[int] = None       # leáll, ha ennyi generáción át nem javul a legjobb; None → 20·n
    tures: float = 1e-9              # ennél kisebb relatív javulás nem számít javulásnak
    seed: Optional[int] = None


def nepesseg_n(n: int) -> int:
    """A népesség a döntési változók számától: max(100, 10·n) – Deb (2011), 9. o. (100); Deb (2000), 320. o. (10·n); S56."""
    return max(100, 10 * int(n))


# --------------------------------------------------------------------------
# Operátorok
# --------------------------------------------------------------------------
def deb_sorrend(cel, sertes):
    """Az egyedek indexei a legjobbtól a legrosszabbig, Deb szabályai szerint."""
    megengedett = sertes <= 0.0
    kulcs = np.where(megengedett, np.nan_to_num(cel, nan=np.inf), sertes)
    return np.lexsort((kulcs, ~megengedett))


def _verseny(rng, rang, db, tornameret):
    jeloltek = rng.integers(0, rang.size, size=(db, tornameret))
    return jeloltek[np.arange(db), np.argmin(rang[jeloltek], axis=1)]


def _sbx(rng, p1, p2, eta, p_c):
    """Korlátos SBX a [0, 1] intervallumon (x_l = 0, x_u = 1) – Deb (2000), A.1–A.2, 335–336. o.:
        u ~ U(0, 1);  β = 1 + 2·min[(x₁ − x_l), (x_u − x₂)]/(x₂ − x₁)  (x₁ < x₂ a rendezett szülők);  α = 2 − β^−(η+1);
        β̄ = (αu)^(1/(η+1)), ha u ≤ 1/α, különben (1/(2 − αu))^(1/(η+1));
        y₁ = 0,5[(x₁ + x₂) − β̄(x₂ − x₁)],  y₂ = 0,5[(x₁ + x₂) + β̄(x₂ − x₁)]   – egy u, egy β̄ mindkét utódhoz.
    Páronként p_c valószínűséggel, azon belül változónként 0,5 valószínűséggel (336. o.). Az utódok értéke változónként
    0,5 valószínűséggel felcserélve (SAJÁT, S12). A képlet a tartományon kívül nem ad utódot; a végső vágás csak a
    lebegőpontos kerekítés ellen véd."""
    db, n = p1.shape
    valt = ((rng.random((db, 1)) < p_c) & (rng.random((db, n)) < 0.5)
            & (np.abs(p1 - p2) > 1e-14))
    y1, y2 = np.minimum(p1, p2), np.maximum(p1, p2)
    d = np.where(valt, y2 - y1, 1.0)
    u = rng.random((db, n))
    beta = 1.0 + 2.0 * np.minimum(y1, 1.0 - y2) / d
    alfa = 2.0 - beta ** -(eta + 1.0)
    bq = np.where(u <= 1.0 / alfa, (u * alfa) ** (1.0 / (eta + 1.0)),
                  (1.0 / (2.0 - u * alfa)) ** (1.0 / (eta + 1.0)))
    u1 = 0.5 * ((y1 + y2) - bq * d)
    u2 = 0.5 * ((y1 + y2) + bq * d)
    csere = rng.random((db, n)) < 0.5
    c1 = np.where(valt, np.where(csere, u2, u1), p1)
    c2 = np.where(valt, np.where(csere, u1, u2), p2)
    return np.clip(c1, 0.0, 1.0), np.clip(c2, 0.0, 1.0)


def _mutacio(rng, X, eta, p_m):
    """Korlátos polinomiális mutáció a [0, 1] intervallumon – Deb (2000), A.4, 336. o.:
        δ = min[(x − x_l), (x_u − x)]/(x_u − x_l);
        δ̄ = [2u + (1 − 2u)(1 − δ)^(η+1)]^(1/(η+1)) − 1,               ha u ≤ 0,5,
        δ̄ = 1 − [2(1 − u) + 2(u − 0,5)(1 − δ)^(η+1)]^(1/(η+1)),        különben;
        y = x + δ̄·Δ_max,  Δ_max = x_u − x_l = 1.   Változónként p_m valószínűséggel."""
    mut = rng.random(X.shape) < p_m
    u = rng.random(X.shape)
    kitevo = 1.0 / (eta + 1.0)
    also = u <= 0.5
    xy = 1.0 - np.minimum(X, 1.0 - X)        # 1 − δ (egyetlen δ, a közelebbi határtól)
    val = np.where(also, 2.0 * u + (1.0 - 2.0 * u) * xy ** (eta + 1.0),
                   2.0 * (1.0 - u) + 2.0 * (u - 0.5) * xy ** (eta + 1.0))
    dq = np.where(also, val ** kitevo - 1.0, 1.0 - val ** kitevo)
    return np.clip(np.where(mut, X + dq, X), 0.0, 1.0)


# --------------------------------------------------------------------------
# Általános mag
# --------------------------------------------------------------------------
def ga_minimalizal(kiertekel: Callable, n: int, beallitas: Optional[GABeallitas] = None) -> dict:
    """kiertekel(X) → (cel, sertes), ahol X alakja (db, n), elemei [0, 1]-ben; sertes ≤ 0 = megengedett.

    Visszaad: x (a legjobb egyed), cel, sertes, kiertekelesek, generaciok és tortenet
    (generációnként a legjobb és az átlagos megengedett célfüggvényérték, valamint a megengedett arány)."""
    b = beallitas or GABeallitas()
    rng = np.random.default_rng(b.seed)
    N = b.nepesseg if b.nepesseg is not None else nepesseg_n(n)
    p_m = b.p_mutacio if b.p_mutacio is not None else 1.0 / n
    max_gen = b.generaciok if b.generaciok is not None else 100 * n    # None: a korábbi (2026-11-17 előtti) alap
    turelem = b.turelem if b.turelem is not None else 20 * n
    n_utod = N - b.elit

    X = rng.random((N, n))
    c, s = (np.asarray(v, dtype=float) for v in kiertekel(X))
    kiertekelesek = N
    tortenet = {"legjobb": [], "atlag": [], "megengedett_arany": []}
    legjobb_eddig, javulas_nelkul, g = np.inf, 0, 0

    for g in range(max_gen + 1):
        sorrend = deb_sorrend(c, s)
        rang = np.empty(N, dtype=int)
        rang[sorrend] = np.arange(N)
        megengedett = s <= 0.0
        tortenet["legjobb"].append(float(c[sorrend[0]]) if megengedett[sorrend[0]] else np.nan)
        tortenet["atlag"].append(float(np.mean(c[megengedett])) if megengedett.any() else np.nan)
        tortenet["megengedett_arany"].append(float(np.mean(megengedett)))

        # leállási feltétel: a legjobb megengedett érték `turelem` generáción át nem javult
        if megengedett[sorrend[0]]:
            uj = c[sorrend[0]]
            if uj < legjobb_eddig - b.tures * abs(legjobb_eddig if np.isfinite(legjobb_eddig) else uj):
                legjobb_eddig, javulas_nelkul = uj, 0
            else:
                javulas_nelkul += 1
            if javulas_nelkul >= turelem:
                break
        if g == max_gen:
            break

        # új generáció: versenyszelekció → SBX → mutáció, plusz elitizmus
        par = (n_utod + 1) // 2
        p1 = X[_verseny(rng, rang, par, b.tornameret)]
        p2 = X[_verseny(rng, rang, par, b.tornameret)]
        u1, u2 = _sbx(rng, p1, p2, b.eta_c, b.p_keresztezes)
        utodok = _mutacio(rng, np.vstack([u1, u2])[:n_utod], b.eta_m, p_m)
        cu, su = (np.asarray(v, dtype=float) for v in kiertekel(utodok))
        kiertekelesek += n_utod
        elit = sorrend[:b.elit]
        X = np.vstack([X[elit], utodok])
        c = np.concatenate([c[elit], cu])
        s = np.concatenate([s[elit], su])

    i = deb_sorrend(c, s)[0]
    return {"x": X[i].copy(), "cel": float(c[i]), "sertes": float(s[i]),
            "kiertekelesek": kiertekelesek, "generaciok": g, "tortenet": tortenet}


# --------------------------------------------------------------------------
# Egy fogásos esztergálás
# --------------------------------------------------------------------------
def optimalizal_ga(feladat, szerszam, gep, gazd, cel="K", beallitas: Optional[GABeallitas] = None):
    """cel: 'K' (legkisebb költség) vagy 't_d' (legkisebb darabidő).
    A változók (vc, f) logaritmikus skálán a keresési határok közé vannak leképezve.
    Visszaad egy szótárat az optimális ponttal (mint a rácskeresés, kiegészítve a konvergencia-
    történettel), vagy None-t, ha nincs megengedett megoldás."""
    vc_lo, vc_hi, f_lo, f_hi = keresesi_hatarok(feladat, szerszam, gep)
    if vc_lo > vc_hi or f_lo > f_hi:
        return None
    lo = np.log([vc_lo, f_lo])
    hi = np.log([vc_hi, f_hi])

    def dekodol(X):
        return np.exp(lo + X * (hi - lo))

    def kiertekel(X):
        P = dekodol(X)
        e = ertekel(P[:, 0], P[:, 1], feladat, szerszam, gep, gazd)
        return e[cel], e["sertes"]

    r = ga_minimalizal(kiertekel, 2, beallitas)
    if r["sertes"] > 0.0:
        return None
    vc, f = dekodol(r["x"])
    eredmeny = pont_eredmeny(float(vc), float(f), feladat, szerszam, gep, gazd, cel)
    eredmeny.update(modszer="ga", kiertekelesek=r["kiertekelesek"], generaciok=r["generaciok"],
                    konvergencia=r["tortenet"])
    return eredmeny
