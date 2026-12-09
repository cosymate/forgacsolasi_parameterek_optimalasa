"""Fúrás tömör anyagba (csigafúró vagy váltólapkás fúró).

Döntési változók: vc (m/min), f (mm/ford); rögzített: d (fúróátmérő), L (furatmélység), l_r (rá- és túlfutás).
    n = 1000·vc/(π·d);   v_f = f·n;   t_g = (L + l_r)/(f·n)          l_r alapértéke 0,3·d (a csúcskúp + ráfutás)
    Forgácsolási teljesítmény és nyomaték (a szerszámgyártói kézikönyvek szokásos alakja – pl. Sandvik Coromant
    Training Handbook, fúrás fejezet; az oldalszám a dolgozatba írás előtt ellenőrizendő):
        h_ex = f/2 · sin κr,  kc = kc11·h_ex^(−mc)·Kγ,  Pc = f·vc·d·kc / 240 000 kW,  Mc = Pc·30 000/(π·n) Nm
    κr itt a csúcsszög fele (pl. 140°-os csúcsszögnél 70°).
"""
from __future__ import annotations

import numpy as np

from .alap import Mezo, Muveletelem, Valtozo, ablak_korlat, kc


class Furas(Muveletelem):
    kod = "furas"
    nev = "fúrás (tömör anyagba)"
    valtozok = (Valtozo("vc", "Vágósebesség vc", "m/min"), Valtozo("f", "Előtolás f", "mm/ford"))
    geometria_mezok = (
        Mezo("d", "Fúróátmérő d", "mm"),
        Mezo("L", "Furatmélység L", "mm"),
        Mezo("l_r", "Rá- és túlfutás l_r", "mm", None, "Üresen hagyva 0,3·d (csúcskúp + ráfutás).", kotelezo=False),
    )
    eltartam_valtozok = ("vc", "f")
    szerszam_mezok = ("kappa_r", "kc11", "mc", "gamma", "gamma_ref", "f_min", "f_max", "vc_min", "vc_max")

    def geometria(self, g):
        ki = super().geometria(g)
        if ki.get("l_r") is None:
            ki["l_r"] = 0.3 * ki["d"]
        return ki

    def foido(self, x, g):
        n = 1000.0 * x["vc"] / (np.pi * g["d"])
        return (g["L"] + g["l_r"]) / (x["f"] * n)

    def jellemzok(self, x, g, sz, gep):
        vc, f = np.asarray(x["vc"], float), np.asarray(x["f"], float)
        n = 1000.0 * vc / (np.pi * g["d"])
        j = {"n": n, "vf": f * n, "t_g": self.foido(x, g)}
        if sz.kc11 is not None and sz.mc is not None:
            hex_ = f / 2.0 * np.sin(np.radians(sz.kappa_r))
            Pc = f * vc * g["d"] * kc(sz, hex_) / 240000.0
            j.update(h=hex_, Pc=Pc, M=Pc * 30000.0 / (np.pi * n))
        return j

    def korlatok(self, jell, x, g, sz, gep, korl):
        f = np.asarray(x["f"], float)
        kh = self._gep_korlatok(jell["n"], gep, {})
        kh["f_max"] = f / gep.f_max
        kh["f_min"] = gep.f_min / f
        if gep.vf_max is not None:
            kh["vf_max"] = jell["vf"] / gep.vf_max
        ablak_korlat(kh, f, sz.f_min, sz.f_max, "szerszam_f")
        if "Pc" in jell:
            kh["teljesitmeny"] = jell["Pc"] / (gep.P_max * gep.eta)
            if gep.M_max is not None:
                kh["nyomatek"] = jell["M"] / gep.M_max
        return kh

    def keresesi_hatarok(self, g, sz, gep):
        vc = [np.pi * g["d"] * gep.n_min / 1000.0, np.pi * g["d"] * gep.n_max / 1000.0]
        f = [gep.f_min, gep.f_max]
        if sz.vc_min is not None: vc[0] = max(vc[0], sz.vc_min)
        if sz.vc_max is not None: vc[1] = min(vc[1], sz.vc_max)
        if sz.f_min is not None: f[0] = max(f[0], sz.f_min)
        if sz.f_max is not None: f[1] = min(f[1], sz.f_max)
        return {"vc": tuple(vc), "f": tuple(f)}
