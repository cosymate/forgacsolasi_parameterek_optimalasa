"""Külső hosszesztergálás (a B-terv folyamatmodulja átköltöztetve; a régi `folyamatmodul.KulsoHosszesztergalas`
változatlanul megmaradt a régi útvonalhoz).

Döntési változók: vc (m/min), f (mm/ford); rögzített: D (a fogás kiinduló átmérője), L, ap.
    n = 1000·vc/(π·D);   t_g = π·D·L/(1000·vc·f)            (ISO 3685 7.3: vc a megmunkálandó felület átmérőjén)
    Kienzle: h = f·sin κr,  b = ap/sin κr,  Fc = kc11·b·h^(1−mc)·Kγ;  Pc = Fc·vc/60000;  M = Fc·D/2000
    Ra: geometriai f²/(32·rε)·1000 (alap) vagy a Seco durva becslése f²·50/rε (Seco Turning 2026.2, 103. o. = 101)
    he (Woxén): ap·f / ((ap − rε(1 − cos κr))/sin κr + κr·rε + f/2)  – a Colding-modellhez
"""
from __future__ import annotations

import numpy as np

from .alap import Mezo, Muveletelem, Valtozo, ablak_korlat, alak, kc


def ra_becsles(f, r_eps, modell: str):
    """Elméleti érdesség, µm. „geometriai”: f²/(32 rε)·1000; „seco”: f²·50/rε (≈ 1,6× óvatosabb)."""
    if modell == "seco":
        return np.power(f, 2) * 50.0 / r_eps
    return np.power(f, 2) / (32.0 * r_eps) * 1000.0


def woxen_he(f, ap, r_eps, kappa_r_deg):
    k = np.radians(kappa_r_deg)
    return ap * f / ((ap - r_eps * (1.0 - np.cos(k))) / np.sin(k) + k * r_eps + f / 2.0)


class KulsoHosszesztergalas(Muveletelem):
    kod = "hosszesztergalas"
    nev = "külső hosszesztergálás"
    valtozok = (Valtozo("vc", "Vágósebesség vc", "m/min"), Valtozo("f", "Előtolás f", "mm/ford"))
    geometria_mezok = (
        Mezo("D", "Kiinduló átmérő D", "mm", None, "A fogás előtti (megmunkálandó) átmérő – az ISO 3685 szerint a vc ezen értelmezett."),
        Mezo("L", "Megmunkált hossz L", "mm"),
        Mezo("ap", "Fogásmélység ap", "mm"),
    )
    eltartam_valtozok = ("vc", "f", "ap")
    szerszam_mezok = ("r_eps", "kappa_r", "kc11", "mc", "gamma", "gamma_ref", "ra_modell",
                      "ap_min", "ap_max", "f_min", "f_max")

    def foido(self, x, g):
        return np.pi * g["D"] * g["L"] / (1000.0 * x["vc"] * x["f"])

    def eltartam_bemenet(self, x, g, sz=None):
        v = super().eltartam_bemenet(x, g, sz)
        if sz is not None and sz.r_eps is not None and "ap" in v:          # a Colding-modellnek he is kell
            v["he"] = woxen_he(v["f"], v["ap"], sz.r_eps, sz.kappa_r)
        return v

    def jellemzok(self, x, g, sz, gep):
        vc, f = np.asarray(x["vc"], float), np.asarray(x["f"], float)
        n = 1000.0 * vc / (np.pi * g["D"])
        j = {"n": n, "vf": f * n, "t_g": self.foido(x, g)}
        if sz.kc11 is not None and sz.mc is not None:
            s = np.sin(np.radians(sz.kappa_r))
            h = f * s
            Fc = kc(sz, h) * (g["ap"] / s) * h
            j.update(h=h, Fc=Fc, Pc=Fc * vc / 60000.0, M=Fc * g["D"] / 2000.0)
        if sz.r_eps is not None and sz.ra_modell != "nincs":
            j["Ra"] = ra_becsles(f, sz.r_eps, sz.ra_modell) + 0.0 * vc
        if sz.r_eps is not None:
            j["he"] = woxen_he(f, g["ap"], sz.r_eps, sz.kappa_r) + 0.0 * vc
        return j

    def korlatok(self, jell, x, g, sz, gep, korl):
        f, sh = np.asarray(x["f"], float), alak(x)
        kh = self._gep_korlatok(jell["n"], gep, {})
        kh["f_max"] = f / gep.f_max
        kh["f_min"] = gep.f_min / f
        if gep.vf_max is not None:
            kh["vf_max"] = jell["vf"] / gep.vf_max
        ablak_korlat(kh, f, sz.f_min, sz.f_max, "lapka_f")
        if sz.ap_max is not None:
            kh["lapka_ap_max"] = np.full(sh, g["ap"] / sz.ap_max)
        if sz.ap_min is not None:
            kh["lapka_ap_min"] = np.full(sh, sz.ap_min / g["ap"])
        if "Pc" in jell:
            kh["teljesitmeny"] = jell["Pc"] / (gep.P_max * gep.eta)
            if gep.F_max is not None:
                kh["ero"] = jell["Fc"] / gep.F_max
            if gep.M_max is not None:
                kh["nyomatek"] = jell["M"] / gep.M_max
        if "Ra" in jell and korl.Ra_max is not None:
            kh["Ra"] = jell["Ra"] / korl.Ra_max
        if korl.LD_max is not None:
            kh["karcsusag"] = np.full(sh, g["L"] / (g["D"] - 2.0 * g["ap"]) / korl.LD_max)
        return kh

    def keresesi_hatarok(self, g, sz, gep):
        vc = [np.pi * g["D"] * gep.n_min / 1000.0, np.pi * g["D"] * gep.n_max / 1000.0]
        f = [gep.f_min, gep.f_max]
        if sz.vc_min is not None: vc[0] = max(vc[0], sz.vc_min)
        if sz.vc_max is not None: vc[1] = min(vc[1], sz.vc_max)
        if sz.f_min is not None: f[0] = max(f[0], sz.f_min)
        if sz.f_max is not None: f[1] = min(f[1], sz.f_max)
        return {"vc": tuple(vc), "f": tuple(f)}
