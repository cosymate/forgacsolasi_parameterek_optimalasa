"""Folyamatmodul: a megmunkálási folyamattól függő részek egy interfész mögött.

A program rétegei:
    folyamatmodul   – a folyamat kinematikája és technológiai modelljei (itt): döntési változók, keresési határok,
                      főidő, forgácsolóerő / teljesítmény / nyomaték, érdesség, egyenértékű forgácsvastagság és a
                      folyamatfüggő korlátok (kihasználtság ≤ 1 alakban)
    közös réteg     – folyamat.ertekel(): éltartam (az éltartam-modelltől), célfüggvények (K, t_d), éltartam-korlátok,
                      a korlátsértés összegzése, az érvényességi tartomány ellenőrzése
    optimalizálók   – rácskeresés, GA (folyamattól függetlenek: csak a változókat és a kiértékelést látják)

Egyetlen megvalósítás: KulsoHosszesztergalas (a dolgozat szűkítése; a szerkezet más folyamatra is bővíthető).
Minden függvény vektorizált (vc és f tetszőleges, egymással broadcastolható tömb).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Protocol, Tuple

import numpy as np


@dataclass(frozen=True)
class Valtozo:
    nev: str
    egyseg: str
    log_skala: bool = True      # az optimalizálók logaritmikus skálán keresnek


class Folyamatmodul(Protocol):
    """A folyamatfüggő részek interfésze."""
    nev: str

    def valtozok(self) -> Tuple[Valtozo, ...]:
        """A döntési változók (sorrendben)."""

    def keresesi_hatarok(self, feladat, szerszam, gep) -> Tuple[float, ...]:
        """(alsó, felső) határpárok a változók sorrendjében, laposítva: (x1_lo, x1_hi, x2_lo, x2_hi, …)."""

    def foido(self, vc, f, feladat):
        """Főidő (min)."""

    def jellemzok(self, vc, f, feladat, szerszam, gep) -> Dict[str, np.ndarray]:
        """A pont technológiai jellemzői (pl. n, t_L, Fc, Pc, M, Ra, he)."""

    def korlatok(self, jell, vc, f, feladat, szerszam, gep) -> Dict[str, np.ndarray]:
        """A folyamatfüggő korlátok kihasználtsága (érték / határ, ≤ 1 a megengedett)."""


class KulsoHosszesztergalas:
    """Külső hosszesztergálás, rögzített fogásmélységgel; döntési változók: vc (m/min) és f (mm/ford).

    Kinematika: n = 1000·vc/(π·D);  főidő t_L = π·D·L/(1000·vc·f)  (D: a fogás kiinduló átmérője).
    Erő: a szerszám erőmodelljéből (Kienzle vagy hatványalak); Pc = Fc·vc/60000;  M = Fc·D/2000.
    Érdesség: a szerszám Ra-modelljéből (illesztett, ill. a tartományon kívül geometriai becslés).
    Egyenértékű forgácsvastagság (Woxén): he = ap·f / ((ap − rε(1 − cos κr))/sin κr + κr·rε + f/2).
    """
    nev = "külső hosszesztergálás"

    def valtozok(self):
        return (Valtozo("vc", "m/min"), Valtozo("f", "mm/ford"))

    # ------------------------------------------------------------------ keresési tér
    def keresesi_hatarok(self, feladat, szerszam, gep):
        """(vc_lo, vc_hi, f_lo, f_hi): a gép ∩ az érvényességi tartomány ∩ a forgácstörési ablak."""
        D = feladat.D
        vc_lo = np.pi * D * gep.n_min / 1000.0
        vc_hi = np.pi * D * gep.n_max / 1000.0
        f_lo, f_hi = gep.f_min, gep.f_max
        if feladat.tartomanyon_belul:
            # az éltartam-modell érvényességi tartománya a vc–f síkon (Coldingnál a vc–he tartomány képe)
            t_vc_min, t_vc_max, t_f_min, t_f_max = szerszam.eltartam.ervenyes_doboz(feladat.ap)
            if t_vc_min is not None: vc_lo = max(vc_lo, t_vc_min)
            if t_vc_max is not None: vc_hi = min(vc_hi, t_vc_max)
            if t_f_min is not None: f_lo = max(f_lo, t_f_min)
            if t_f_max is not None: f_hi = min(f_hi, t_f_max)
        a = szerszam.ablak
        if a.f_also is not None: f_lo = max(f_lo, a.f_also * feladat.ap ** a.kitevo)
        if a.f_felso is not None: f_hi = min(f_hi, a.f_felso * feladat.ap ** a.kitevo)
        return vc_lo, vc_hi, f_lo, f_hi

    # ------------------------------------------------------------------ technológiai modellek
    def fordulatszam(self, vc, feladat):
        return 1000.0 * vc / (np.pi * feladat.D)

    def foido(self, vc, f, feladat):
        return np.pi * feladat.D * feladat.L / (1000.0 * vc * f)

    def forgacsolo_ero(self, vc, f, feladat, szerszam):
        return szerszam.ero.ero(vc, f, feladat.ap)

    def teljesitmeny(self, Fc, vc):
        return Fc * vc / 60000.0

    def nyomatek(self, Fc, feladat):
        return Fc * feladat.D / 2000.0

    def erdesseg(self, vc, f, feladat, szerszam):
        """(Ra, becsült-e) – a becsült jelzés a geometriai képletre utal."""
        return szerszam.ra.ra(vc, f, feladat.ap), getattr(szerszam.ra, "cimke", "") == "becsült"

    def ekvivalens_forgacsvastagsag(self, f, ap, r_eps, kappa_r_deg):
        """Woxén-féle egyenértékű forgácsvastagság (mm); érvényes, ha ap > rε(1 − cos κr) és f ≤ 2rε."""
        k = np.radians(kappa_r_deg)
        return ap * f / ((ap - r_eps * (1.0 - np.cos(k))) / np.sin(k) + k * r_eps + f / 2.0)

    def jellemzok(self, vc, f, feladat, szerszam, gep):
        j = {"n": self.fordulatszam(vc, feladat), "t_L": self.foido(vc, f, feladat)}
        if szerszam.ero is not None:
            Fc = self.forgacsolo_ero(vc, f, feladat, szerszam)
            j.update(Fc=Fc, Pc=self.teljesitmeny(Fc, vc), M=self.nyomatek(Fc, feladat))
        if szerszam.ra is not None:
            j["Ra"], _ = self.erdesseg(vc, f, feladat, szerszam)
        return j

    # ------------------------------------------------------------------ korlátok
    def korlatok(self, jell, vc, f, feladat, szerszam, gep):
        """Gép (n, f, v_f, P, F, M), munkadarab (karcsúság), lapka (forgácstörési ablak), felület (Ra)."""
        n, ap, D = jell["n"], feladat.ap, feladat.D
        kh = {"n_max": n / gep.n_max, "n_min": gep.n_min / n, "f_max": f / gep.f_max, "f_min": gep.f_min / f}
        if gep.vf_max is not None:
            kh["vf_max"] = f * n / gep.vf_max
        if feladat.LD_max is not None:
            # karcsúság a fogás utáni átmérővel; (vc, f)-független → vagy mindenhol teljesül, vagy sehol
            kh["karcsusag"] = np.full(np.broadcast(vc, f).shape, feladat.L / (D - 2.0 * ap) / feladat.LD_max)
        a = szerszam.ablak
        if a.f_felso is not None:
            kh["forgacstores_felso"] = f / (a.f_felso * ap ** a.kitevo)
        if a.f_also is not None:
            kh["forgacstores_also"] = (a.f_also * ap ** a.kitevo) / f
        if "Fc" in jell:
            kh["teljesitmeny"] = jell["Pc"] / (gep.P_max * gep.eta)
            if gep.F_max is not None:
                kh["ero"] = jell["Fc"] / gep.F_max
            if gep.M_max is not None:
                kh["nyomatek"] = jell["M"] / gep.M_max
        if "Ra" in jell and feladat.Ra_max is not None:
            kh["Ra"] = jell["Ra"] / feladat.Ra_max
        return kh


ALAPERTELMEZETT = KulsoHosszesztergalas()
