"""Többfogásos külső hosszesztergálás: determinisztikus fogásfelosztás (nagyoló + simító) és optimálás.

Fogásfelosztás:
    Δ = (D0 − Dv)/2;  a simító fogásmélység ap,f rögzített;  n = ⌈(Δ − ap,f)/ap,r,max⌉;  ap,r = (Δ − ap,f)/n.
    A nagyoló fogások azonos vc,r és f,r értékkel futnak (állandó vágósebesség, G96), mindegyik a saját
    kiinduló átmérőjével számolva:  D_i = D0 − 2·i·ap,r.  A simító fogás átmérője D0 − 2·n·ap,r.

Célfüggvények (a fogások összege; a szerszámél elhasználódása a Σ t_L,i/T_i hányaddal, lineáris halmozódás):
    K   = K_M·(Σ t_L,i + t_mell) + (K_M·t_cs + K_S)·Σ t_L,i/T_i
    t_d = Σ t_L,i + t_mell + t_cs·Σ t_L,i/T_i
Az érdességkorlát csak a simító fogásra vonatkozik.

A célfüggvény és a korlátok szakaszonként szétválnak, ezért a négyváltozós feladat optimuma a két
kétváltozós szakaszfeladat optimumából áll – ez adja a GA egzakt (rácskereséses) referenciáját.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .folyamat import Feladat, Gazdasagi, Gep, Szerszam, ertekel, keresesi_hatarok, pont_eredmeny
from .genetikus import GABeallitas, ga_minimalizal
from .racskereses import racs_minimalizal


@dataclass
class TobbfogasosFeladat:
    D0: float                              # mm, nyersdarab-átmérő
    Dv: float                              # mm, kész átmérő
    L: float                               # mm, megmunkált hossz
    Ra_max: Optional[float] = None         # µm, a simító fogásra
    ap_simito: float = 0.5                 # mm, kívánt simító fogásmélység
    ap_nagyolo_max: Optional[float] = None # mm; None → a nagyoló modell ap_max-a
    tartomanyon_belul: bool = True
    T_min: Optional[float] = None          # min, legkisebb éltartam (minden fogásra)
    T_max: Optional[float] = None          # min, legnagyobb éltartam (minden fogásra)
    LD_max: Optional[float] = None         # megengedett karcsúság L/D (a fogás utáni átmérővel)
    burok: Optional[bool] = None           # a konvex burok korlát-e (None = a modell alapértéke), lásd Feladat
    burok_margo: float = 0.0


@dataclass
class Fogasterv:
    ap_nagyolo: float
    n_nagyolo: int
    ap_simito: float
    D_nagyolo: List[float]                 # az egyes nagyoló fogások kiinduló átmérője
    D_simito: float
    figyelmeztetesek: List[str] = field(default_factory=list)

    @property
    def leiras(self) -> str:
        if self.n_nagyolo == 0:
            return _v(f"egyetlen fogás, ap = {self.ap_simito:.3g} mm")
        return _v(f"{self.n_nagyolo} × {self.ap_nagyolo:.3f} mm nagyoló + 1 × {self.ap_simito:.3g} mm simító")


@dataclass
class _Szakasz:
    nev: str
    szerszam: Szerszam
    ap: float
    D_lista: List[float]
    Ra_max: Optional[float]

    def feladatok(self, f: TobbfogasosFeladat):
        return [Feladat(D=D, L=f.L, ap=self.ap, Ra_max=self.Ra_max, tartomanyon_belul=f.tartomanyon_belul,
                        T_min=f.T_min, T_max=f.T_max, LD_max=f.LD_max, burok=f.burok, burok_margo=f.burok_margo)
                for D in self.D_lista]


def _v(szoveg: str) -> str:
    """Tizedesvessző a figyelmeztetések számaiban (a mondatvégi pontot nem érinti)."""
    return re.sub(r"(\d)\.(\d)", r"\1,\2", szoveg)


def fogasterv(feladat: TobbfogasosFeladat, nagyolo: Szerszam, simito: Optional[Szerszam] = None) -> Fogasterv:
    """A determinisztikus fogásfelosztás. A simító fogásmélységet a simító modell érvényességi
    tartományába igazítja (nem extrapolálunk), és ezt figyelmeztetésben jelzi."""
    simito = simito or nagyolo
    figy = []
    delta = (feladat.D0 - feladat.Dv) / 2.0
    if delta <= 0:
        raise ValueError("A kész átmérőnek kisebbnek kell lennie a nyersdarab-átmérőnél.")

    ap_f = feladat.ap_simito
    ts = simito.eltartam.tartomany
    if feladat.tartomanyon_belul:
        if ts.ap_min is not None and ap_f < ts.ap_min:
            figy.append(_v(f"A simító fogásmélység {ap_f:g} → {ts.ap_min:g} mm (a simító modell ap_min-je)."))
            ap_f = ts.ap_min
        if ts.ap_max is not None and ap_f > ts.ap_max:
            figy.append(_v(f"A simító fogásmélység {ap_f:g} → {ts.ap_max:g} mm (a simító modell ap_max-a)."))
            ap_f = ts.ap_max

    if delta <= ap_f + 1e-9:
        if delta < ap_f - 1e-9:
            figy.append(_v(f"A ráhagyás (Δ = {delta:g} mm) kisebb a simító fogásmélységnél: egyetlen, Δ mélységű fogás."))
        return Fogasterv(0.0, 0, delta, [], feladat.D0, figy)

    tn = nagyolo.eltartam.tartomany
    ap_r_max = feladat.ap_nagyolo_max if feladat.ap_nagyolo_max is not None else math.inf
    if feladat.tartomanyon_belul and tn.ap_max is not None:
        ap_r_max = min(ap_r_max, tn.ap_max)
    if not math.isfinite(ap_r_max):
        raise ValueError("Add meg az ap_nagyolo_max-ot: a nagyoló modellnek nincs ap_max-a.")
    n = math.ceil((delta - ap_f) / ap_r_max - 1e-9)
    ap_r = (delta - ap_f) / n
    if feladat.tartomanyon_belul and tn.ap_min is not None and ap_r < tn.ap_min * (1 - 1e-9):
        figy.append(_v(f"A nagyoló fogásmélység ({ap_r:.3f} mm) a nagyoló modell ap_min-je ({tn.ap_min:g} mm) alatt "
                       f"van – a tartományon belül nincs megengedett megoldás."))
    D_r = [feladat.D0 - 2.0 * i * ap_r for i in range(n)]
    return Fogasterv(ap_r, n, ap_f, D_r, feladat.D0 - 2.0 * n * ap_r, figy)


def fogastervek(feladat: TobbfogasosFeladat, nagyolo: Szerszam, simito: Optional[Szerszam] = None) -> List[Fogasterv]:
    """A jelölt fogástervek: a szabványos felosztás (nagyoló + simító), valamint – ha a teljes ráhagyás
    egy fogással is leválasztható (a simító modell ap-tartományán és a megadott ap_nagyolo_max-on belül) –
    az egyetlen fogás. Az optimáló mindkettőt kiértékeli, és a jobbat választja."""
    simito = simito or nagyolo
    szabvanyos = fogasterv(feladat, nagyolo, simito)
    jeloltek = [szabvanyos]
    if szabvanyos.n_nagyolo > 0:
        delta = (feladat.D0 - feladat.Dv) / 2.0
        ts = simito.eltartam.tartomany
        bent = not feladat.tartomanyon_belul or ((ts.ap_min is None or delta >= ts.ap_min * (1 - 1e-9))
                                                 and (ts.ap_max is None or delta <= ts.ap_max * (1 + 1e-9)))
        if bent and (feladat.ap_nagyolo_max is None or delta <= feladat.ap_nagyolo_max * (1 + 1e-9)):
            jeloltek.append(Fogasterv(0.0, 0, delta, [], feladat.D0, []))
    return jeloltek


def _szakaszok(feladat, terv, nagyolo, simito):
    sz = []
    if terv.n_nagyolo > 0:
        sz.append(_Szakasz("nagyoló", nagyolo, terv.ap_nagyolo, terv.D_nagyolo, None))
    sz.append(_Szakasz("simító", simito, terv.ap_simito, [terv.D_simito], feladat.Ra_max))
    return sz


def _szakasz_ertekel(vc, f, szakasz, feladat, gep, gazd):
    """A szakasz fogásainak összegzett főideje, élhasználata és korlátsértése; J_K és J_td a szakasz
    hozzájárulása a darabköltséghez, ill. a darabidőhöz (a mellékidő nélkül)."""
    t_L = kopas = sertes = 0.0
    for fe in szakasz.feladatok(feladat):
        e = ertekel(vc, f, fe, szakasz.szerszam, gep, gazd)
        t_L = t_L + e["t_L"]
        kopas = kopas + e["t_L"] / e["T"]
        sertes = sertes + e["sertes"]
    return {"t_L": t_L, "kopas": kopas, "sertes": sertes,
            "K": gazd.K_M * t_L + (gazd.K_M * gazd.t_cs + gazd.K_S) * kopas,
            "t_d": t_L + gazd.t_cs * kopas}


def _szakasz_hatarok(szakasz, feladat, gep):
    """A szakasz minden fogására érvényes keresési határok metszete."""
    h = np.array([keresesi_hatarok(fe, szakasz.szerszam, gep) for fe in szakasz.feladatok(feladat)])
    return h[:, 0].max(), h[:, 1].min(), h[:, 2].max(), h[:, 3].min()


def optimalizal_tobbfogas(feladat: TobbfogasosFeladat, nagyolo: Szerszam, gep: Gep, gazd: Gazdasagi,
                          cel: str = "K", simito: Optional[Szerszam] = None, modszer: str = "ga",
                          beallitas: Optional[GABeallitas] = None, pontok: int = 400, finomitas: int = 3):
    """cel: 'K' vagy 't_d'. modszer: 'ga' – négyváltozós GA (vc,r, f,r, vc,f, f,f); 'pso' – ugyanez részecskerajjal
    (beallitas=PSOBeallitas); 'racs' – szakaszonkénti rácskeresés (a szétválás miatt egzakt referencia);
    'egzakt' – szakaszonkénti log-konvex megoldás (csak hatványfüggvényes modellekre).
    A jelölt fogástervek (`fogastervek()`) közül a célfüggvény szerint jobbat választja.
    Visszaad egy szótárat (összesített jellemzők, fogásonkénti részletek, fogásterv, a vizsgált
    alternatívák), vagy None-t, ha egyik terv mellett sincs megengedett megoldás."""
    simito = simito or nagyolo
    eredmenyek = [(t, _optimalizal_terv(t, feladat, nagyolo, simito, gep, gazd, cel, modszer, beallitas, pontok,
                                        finomitas)) for t in fogastervek(feladat, nagyolo, simito)]
    jok = [(t, e) for t, e in eredmenyek if e is not None]
    if not jok:
        return None
    terv, legjobb = min(jok, key=lambda te: te[1][cel])
    legjobb["kiertekelesek"] = sum(e["kiertekelesek"] for _, e in jok)
    legjobb["alternativak"] = [{"fogasterv": t.leiras, cel: (e[cel] if e else None), "valasztott": t is terv}
                               for t, e in eredmenyek]
    if len(eredmenyek) > 1:
        legjobb["figyelmeztetesek"] = list(terv.figyelmeztetesek)
    return legjobb


def _optimalizal_terv(terv, feladat, nagyolo, simito, gep, gazd, cel, modszer, beallitas, pontok, finomitas):
    """Egy adott fogásterv optimálása (lásd optimalizal_tobbfogas)."""
    szakaszok = _szakaszok(feladat, terv, nagyolo, simito)
    hatarok = [_szakasz_hatarok(s, feladat, gep) for s in szakaszok]
    if any(h[0] > h[1] or h[2] > h[3] for h in hatarok):   # egyenlő határ = rögzített változó
        return None

    tortenet, generaciok = None, None
    if modszer == "racs":
        pontok_vf, kiertekelesek = [], 0
        for s, h in zip(szakaszok, hatarok):
            def kiertekel(V, F, s=s):
                e = _szakasz_ertekel(V, F, s, feladat, gep, gazd)
                return e[cel], e["sertes"]
            p, k = racs_minimalizal(kiertekel, h, pontok, finomitas)
            kiertekelesek += k
            if p is None:
                return None
            pontok_vf.append(p)
    elif modszer == "egzakt":
        # rögzített fogástervnél a feladat szakaszonként szétesik, és minden szakasz log-konvex (forgacs_opt.egzakt)
        from .egzakt import szakasz_optimum
        pontok_vf, kiertekelesek = [], 0
        for s in szakaszok:
            p, k = szakasz_optimum(s, feladat, gep, gazd, cel)
            kiertekelesek += k
            if p is None:
                return None
            pontok_vf.append(p)
    elif modszer in ("ga", "pso"):
        lo = np.log([[h[0], h[2]] for h in hatarok]).ravel()
        hi = np.log([[h[1], h[3]] for h in hatarok]).ravel()

        def dekodol(X):
            return np.exp(lo + X * (hi - lo))

        mellek = gazd.K_M * gazd.t_mell if cel == "K" else gazd.t_mell   # állandó tag: a történet a valódi célfüggvény

        def kiertekel(X):
            P = dekodol(X)
            ossz, sertes = mellek, 0.0
            for j, s in enumerate(szakaszok):
                e = _szakasz_ertekel(P[:, 2 * j], P[:, 2 * j + 1], s, feladat, gep, gazd)
                ossz, sertes = ossz + e[cel], sertes + e["sertes"]
            return ossz, sertes

        if modszer == "ga":
            r = ga_minimalizal(kiertekel, 2 * len(szakaszok), beallitas)
        else:
            from .raj import raj_minimalizal
            r = raj_minimalizal(kiertekel, 2 * len(szakaszok), beallitas)
        if r["sertes"] > 0.0:
            return None
        P = dekodol(r["x"])
        pontok_vf = [(float(P[2 * j]), float(P[2 * j + 1])) for j in range(len(szakaszok))]
        kiertekelesek, generaciok, tortenet = r["kiertekelesek"], r["generaciok"], r["tortenet"]
    else:
        raise ValueError(f"Ismeretlen módszer: {modszer!r} (lehetséges: ga, pso, egzakt, racs)")

    # összesítés és fogásonkénti részletek
    t_L = kopas = 0.0
    fogasok, szakasz_eredmeny = [], {}
    for s, (vc, f) in zip(szakaszok, pontok_vf):
        e = _szakasz_ertekel(vc, f, s, feladat, gep, gazd)
        t_L, kopas = t_L + float(e["t_L"]), kopas + float(e["kopas"])
        szakasz_eredmeny[s.nev] = {"vc": vc, "f": f, "ap": s.ap, "fogasszam": len(s.D_lista),
                                   "t_L": float(e["t_L"]), "elhasznalt_el": float(e["kopas"])}
        for fe in s.feladatok(feladat):
            p = pont_eredmeny(vc, f, fe, s.szerszam, gep, gazd, cel)
            p.update(tipus=s.nev, D=fe.D, ap=fe.ap)
            fogasok.append(p)
    K = gazd.K_M * (t_L + gazd.t_mell) + (gazd.K_M * gazd.t_cs + gazd.K_S) * kopas
    t_d = t_L + gazd.t_mell + gazd.t_cs * kopas
    eredmeny = {"cel": cel, "K": K, "t_d": t_d, "t_L": t_L, "elhasznalt_el": kopas,
                "szakaszok": szakasz_eredmeny, "fogasok": fogasok, "fogasterv": terv,
                "figyelmeztetesek": list(terv.figyelmeztetesek),
                "modszer": modszer, "kiertekelesek": kiertekelesek}
    if tortenet is not None:
        eredmeny.update(generaciok=generaciok, konvergencia=tortenet)
    return eredmeny
