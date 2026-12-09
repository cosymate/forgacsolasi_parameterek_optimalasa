"""Homlokmarás (síkmarás homlokmaróval, egy fogásban).

Döntési változók: vc (m/min), fz (mm/fog); rögzített: L (marási hossz), D_c (maróátmérő), z (élszám), ae (fogásszélesség),
ap (fogásmélység), l_be (be- és kifutás).
    n = 1000·vc/(π·D_c);  v_f = fz·z·n;  t_g = (L + l_be)/v_f        l_be alapértéke D_c/2 + 2 mm (felülírható)
    Közepes forgácsvastagság (a szerszámgyártói kézikönyvek alakja, pl. Sandvik Coromant; oldalszám ellenőrizendő):
        h_m = sin κr · 180 · ae · fz / (π · D_c · arcsin(ae/D_c)) – az arcsin fokban
    kc = kc11·h_m^(−mc)·Kγ;  Pc = ap·ae·v_f·kc / (60·10⁶) kW;  Mc = Pc·30 000/(π·n) Nm
Az éltartam a fogásszélességtől is függ (a Seco Milling 2026.2, 940. o. = 938 „Speed Factor”-a azonos éltartamra):
ezért az éltartam-változók között az ae is szerepel.
"""
from __future__ import annotations

import numpy as np

from .alap import Mezo, Muveletelem, Valtozo, ablak_korlat, kc


class Homlokmaras(Muveletelem):
    kod = "homlokmaras"
    nev = "homlokmarás"
    valtozok = (Valtozo("vc", "Vágósebesség vc", "m/min"), Valtozo("fz", "Fogankénti előtolás fz", "mm/fog"))
    geometria_mezok = (
        Mezo("L", "Marási hossz L", "mm"),
        Mezo("D_c", "Maróátmérő D_c", "mm"),
        Mezo("z", "Élszám z", "–"),
        Mezo("ae", "Fogásszélesség ae", "mm"),
        Mezo("ap", "Fogásmélység ap", "mm"),
        Mezo("l_be", "Be- és kifutás l_be", "mm", None, "Üresen hagyva D_c/2 + 2 mm.", kotelezo=False),
    )
    eltartam_valtozok = ("vc", "fz", "ae", "ap")
    szerszam_mezok = ("kappa_r", "kc11", "mc", "gamma", "gamma_ref", "f_min", "f_max", "vc_min", "vc_max")

    def geometria(self, g):
        ki = super().geometria(g)
        if ki.get("l_be") is None:
            ki["l_be"] = ki["D_c"] / 2.0 + 2.0
        if ki["ae"] > ki["D_c"]:
            raise ValueError("homlokmarás: a fogásszélesség (ae) nem lehet nagyobb a maróátmérőnél (D_c).")
        return ki

    def _n(self, vc, g):
        return 1000.0 * vc / (np.pi * g["D_c"])

    def foido(self, x, g):
        return (g["L"] + g["l_be"]) / (x["fz"] * g["z"] * self._n(x["vc"], g))

    def kozepes_forgacsvastagsag(self, fz, g, kappa_r):
        szog = np.degrees(np.arcsin(g["ae"] / g["D_c"]))
        return np.sin(np.radians(kappa_r)) * 180.0 * g["ae"] * fz / (np.pi * g["D_c"] * szog)

    def jellemzok(self, x, g, sz, gep):
        vc, fz = np.asarray(x["vc"], float), np.asarray(x["fz"], float)
        n = self._n(vc, g)
        vf = fz * g["z"] * n
        j = {"n": n, "vf": vf, "t_g": self.foido(x, g)}
        if sz.kc11 is not None and sz.mc is not None:
            hm = self.kozepes_forgacsvastagsag(fz, g, sz.kappa_r)
            Pc = g["ap"] * g["ae"] * vf * kc(sz, hm) / 60.0e6
            j.update(h=hm, Pc=Pc, M=Pc * 30000.0 / (np.pi * n))
        return j

    def korlatok(self, jell, x, g, sz, gep, korl):
        fz = np.asarray(x["fz"], float)
        kh = self._gep_korlatok(jell["n"], gep, {})
        if gep.vf_max is not None:
            kh["vf_max"] = jell["vf"] / gep.vf_max
        ablak_korlat(kh, fz, sz.f_min, sz.f_max, "szerszam_fz")
        if "Pc" in jell:
            kh["teljesitmeny"] = jell["Pc"] / (gep.P_max * gep.eta)
            if gep.M_max is not None:
                kh["nyomatek"] = jell["M"] / gep.M_max
        return kh

    def keresesi_hatarok(self, g, sz, gep):
        vc = [np.pi * g["D_c"] * gep.n_min / 1000.0, np.pi * g["D_c"] * gep.n_max / 1000.0]
        fz = [sz.f_min if sz.f_min is not None else 0.02, sz.f_max if sz.f_max is not None else 0.6]
        if sz.vc_min is not None: vc[0] = max(vc[0], sz.vc_min)
        if sz.vc_max is not None: vc[1] = min(vc[1], sz.vc_max)
        return {"vc": tuple(vc), "fz": tuple(fz)}

    def log_konvex_korlatok(self, sz):
        # h_m fz-ben lineáris, ae rögzített → minden korlát monom
        return True
