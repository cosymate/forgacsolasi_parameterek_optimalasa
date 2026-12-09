"""Referenciabeállítások a hatékonyságnövelés becsléséhez (feladatkiírás 8. pont).

Három referencia:
  a) katalógus       – a lapkagyártó ajánlott tartományának közepe (az adatbázis Referencia lapjáról)
  b) tartományközép  – a modell érvényességi tartományának (mértani) közepe
  c) klasszikus      – Horváth–Somló 2.1.2: a legnagyobb megengedett előtolás, majd a gazdaságos
                       (költség) ill. termelékenységi (idő) éltartamhoz tartozó vágósebesség,
                       az erő- és teljesítménykorlát figyelembevétele nélkül
"""
from __future__ import annotations

import numpy as np

from .folyamat import burkon_belul, ertekel, keresesi_hatarok as _hatarok


_F_FUGGO = ("Ra", "ero", "nyomatek", "forgacstores_felso", "f_max", "vf_max")
_V_FUGGO = ("teljesitmeny", "n_max", "T_min")


def megengedhetove_tesz(vc, f, feladat, szerszam, gep, gazd, max_lepes=3000):
    """Úgy módosítja a pontot, ahogy egy gépkezelő tenné: a tartományba szorítja, majd az
    előtolásfüggő korlát (érdesség, erő, nyomaték) sértésekor az előtolást, a sebességfüggő
    korlát (teljesítmény, fordulatszám) sértésekor a sebességet csökkenti 1%-os lépésekben."""
    vc_lo, vc_hi, f_lo, f_hi = _hatarok(feladat, szerszam, gep)
    vc, f = float(np.clip(vc, vc_lo, vc_hi)), float(np.clip(f, f_lo, f_hi))
    for _ in range(max_lepes):
        kh = ertekel(vc, f, feladat, szerszam, gep, gazd)["kihasznaltsag"]
        sert = [k for k, v in kh.items() if float(v) > 1.0 + 1e-9]
        if not sert:
            break
        if any(k in _F_FUGGO for k in sert) and f > f_lo:
            f = max(f * 0.99, f_lo)
        elif any(k in _V_FUGGO for k in sert) and vc > vc_lo:
            vc = max(vc * 0.99, vc_lo)
        elif ("n_min" in sert or "T_max" in sert) and vc < vc_hi:
            vc = min(vc * 1.01, vc_hi)
        elif "f_min" in sert or "forgacstores_also" in sert:
            f = min(f * 1.01, f_hi)
        else:
            break
    return vc, f


def _pont(nev, vc, f, feladat, szerszam, gep, gazd, megjegyzes="", korrigal=True):
    eredeti = (float(vc), float(f))
    e0 = ertekel(vc, f, feladat, szerszam, gep, gazd)
    sert0 = [k for k, v in e0["kihasznaltsag"].items() if float(v) > 1.0 + 1e-9]
    tart0 = bool(szerszam.eltartam.ervenyes(vc, f, feladat.ap))
    if korrigal and (sert0 or not tart0):
        vc, f = megengedhetove_tesz(vc, f, feladat, szerszam, gep, gazd)
        megjegyzes += (f" Eredetileg vc = {eredeti[0]:.1f}, f = {eredeti[1]:.3f} – megsértve: "
                       f"{', '.join(sert0 + ([] if tart0 else ['érvényességi tartomány']))}; a megengedett tartományba korrigálva.")
    e = ertekel(vc, f, feladat, szerszam, gep, gazd)
    kh = {k: float(v) for k, v in e["kihasznaltsag"].items()}
    tartomanyban = bool(szerszam.eltartam.ervenyes(vc, f, feladat.ap))
    megsertett = [k for k, v in kh.items() if v > 1.0 + 1e-9]
    if not tartomanyban:
        megjegyzes += " A pont a modell érvényességi tartományán kívül esik – az értékek extrapoláltak."
    belul = burkon_belul(vc, f, feladat, szerszam)
    if tartomanyban and belul is False:
        megjegyzes += " A pont a mérési pontok konvex burkán kívül esik – az éltartam extrapolált."
    return {"nev": nev, "vc": float(vc), "f": float(f), "K": float(e["K"]), "t_d": float(e["t_d"]),
            "T": float(e["T"]), "megengedett": not megsertett and tartomanyban,
            "megsertett_korlatok": megsertett, "tartomanyban": tartomanyban, "burkon_belul": belul,
            "korrigalt": bool(korrigal and (sert0 or not tart0)), "eredeti_vc": eredeti[0], "eredeti_f": eredeti[1],
            "eredeti_megsertett": sert0 + ([] if tart0 else ["érvényességi tartomány"]),
            "megjegyzes": megjegyzes.strip()}


def katalogus(vc_ref, f_ref, feladat, szerszam, gep, gazd):
    if vc_ref is None or f_ref is None:
        return None
    return _pont("katalógus", vc_ref, f_ref, feladat, szerszam, gep, gazd,
                 "Hasonló mai lapka ajánlott tartományának közepe.")


def tartomany_kozep(feladat, szerszam, gep, gazd):
    vc_lo, vc_hi, f_lo, f_hi = _hatarok(feladat, szerszam, gep)
    return _pont("tartományközép", np.sqrt(vc_lo * vc_hi), np.sqrt(f_lo * f_hi),
                 feladat, szerszam, gep, gazd, "A keresési tartomány mértani közepe.")


def klasszikus(feladat, szerszam, gep, gazd, cel="K"):
    """A helyi Taylor-kitevővel (m: kiterjesztett/egyszerű Taylornál állandó, Coldingnál N0 − L·ln he, azaz f-függő)
    T_E = (1/m − 1)·(t_cs + K_S/K_M), ill. T_P = (1/m − 1)·t_cs. None, ha a kitevő nem esik (0, 1)-be."""
    model = szerszam.eltartam
    C = gazd.t_cs + gazd.K_S / gazd.K_M if cel == "K" else gazd.t_cs   # gazdaságos / termelékenységi éltartam

    def T_cel(ff):
        m = float(model.m_hatekony(ff, feladat.ap))
        return (1.0 / m - 1.0) * C if 0.0 < m < 1.0 else np.nan

    _, _, f_lo, f_hi = _hatarok(feladat, szerszam, gep)
    f = f_hi
    # a legnagyobb előtolás, amelynél az érdességkorlát még teljesül (felezéses keresés)
    if feladat.Ra_max is not None and szerszam.ra is not None:
        def ra_ok(ff):
            vc = model.sebesseg(T_cel(ff), ff, feladat.ap)
            return float(szerszam.ra.ra(vc, ff, feladat.ap)) <= feladat.Ra_max
        if not ra_ok(f_hi):
            lo, hi = f_lo, f_hi
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if ra_ok(mid) else (lo, mid)
            f = lo
    T = T_cel(f)
    if not np.isfinite(T):
        return None
    vc = float(model.sebesseg(T, f, feladat.ap))
    nev = "klasszikus (T_E)" if cel == "K" else "klasszikus (T_P)"
    return _pont(nev, vc, f, feladat, szerszam, gep, gazd,
                 f"Legnagyobb megengedett előtolás, T = {T:.2f} min; erő- és teljesítménykorlát nélkül.")


def rogzitett_eltartam(feladat, szerszam, gep, gazd, T: float, cel="K", pontok=4000, finomitas=3):
    """A „katalógus-logika”: rögzített éltartam mellett a legjobb (f, vc) pont. Rögzített T-nél a vc az f-ből a
    Taylor-egyenlettel adódik (vc = Cv / (T^m · f^yv · ap^xv)), így egyváltozós keresés marad – az egyenlőségi
    korlátot pontosan teljesíti (a rács és a GA erre nem alkalmas). A szemléltető elemzéshez: rögzített T mellett
    K és t_d is a főidő monoton függvénye, ezért a két célfüggvény optimuma egybeesik.
    Visszaad egy referenciapontot (mint a többi referencia), vagy None-t, ha nincs megengedett pont."""
    from dataclasses import replace
    fe = replace(feladat, T_min=None, T_max=None)
    _, _, f_lo, f_hi = _hatarok(fe, szerszam, gep)
    if f_lo > f_hi:
        return None
    lo, hi, legjobb = np.log(f_lo), np.log(f_hi), None
    for _ in range(finomitas + 1):
        F = np.exp(np.linspace(lo, hi, pontok))
        V = szerszam.eltartam.sebesseg(T, F, fe.ap)
        e = ertekel(V, F, fe, szerszam, gep, gazd)
        ertek = np.where(e["ok"], e[cel], np.inf)
        i = int(np.argmin(ertek))
        if not np.isfinite(ertek[i]):
            break
        legjobb = float(F[i])
        lepes = 2 * (hi - lo) / (pontok - 1)
        lo, hi = max(np.log(legjobb) - lepes, np.log(f_lo)), min(np.log(legjobb) + lepes, np.log(f_hi))
    if legjobb is None:
        return None
    vc = float(szerszam.eltartam.sebesseg(T, legjobb, fe.ap))
    return _pont(f"rögzített éltartam (T = {T:g} min)", vc, legjobb, fe, szerszam, gep, gazd,
                 "A legjobb pont rögzített éltartam mellett (katalógus-logika).", korrigal=False)


def osszehasonlit(optimum: dict, referenciak: list, cel: str):
    """Megtakarítás %-ban az optimumhoz képest, referenciánként."""
    sorok = []
    for r in referenciak:
        if r is None:
            continue
        sorok.append({**r, "megtakaritas_%": 100.0 * (r[cel] - optimum[cel]) / r[cel]})
    return sorok
