"""Az adatbázis (Excel) beolvasása és a modellobjektumok felépítése."""
from __future__ import annotations

import math
import warnings

import pandas as pd

from .modellek import (TaylorModell, EgyszeruTaylor, ColdingModell, KienzleModell, GeometriaiRa, IllesztettRa,
                       Tartomany)
from .folyamat import Szerszam, ForgacstoresiAblak, Gazdasagi


def _szam(x):
    """NaN / üres / szöveg → None, egyébként float."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


MODELLTIPUSOK = ("taylor_egyszeru", "taylor_kiterjesztett", "colding")


def _tipus(sor) -> str:
    """A Modell lap `modelltipus` oszlopa; üres (vagy hiányzó oszlop) = kiterjesztett Taylor (visszafelé kompatibilis)."""
    t = sor.get("modelltipus")
    return "taylor_kiterjesztett" if t is None or (isinstance(t, float) and math.isnan(t)) else str(t).strip()


class Adatbazis:
    def __init__(self, utvonal: str):
        self.utvonal = utvonal
        lapok = pd.read_excel(utvonal, sheet_name=["Anyag", "Lapka", "Parositas", "Modell", "Referencia"])
        self.referencia_lap = lapok["Referencia"].dropna(subset=["Parositas_ID"])
        self.referencia_lap = self.referencia_lap[self.referencia_lap["Parositas_ID"].astype(str).str.match(r"^P\d+")].set_index("Parositas_ID")
        self.anyag = lapok["Anyag"].dropna(subset=["Anyag_ID"]).set_index("Anyag_ID")
        self.lapka = lapok["Lapka"].dropna(subset=["Lapka_ID"]).set_index("Lapka_ID")
        self.parositas = lapok["Parositas"].dropna(subset=["Parositas_ID"]).set_index("Parositas_ID")
        modell = lapok["Modell"]
        self.modell = modell[modell["Modell_ID"].astype(str).str.match(r"^M\d+")].set_index("Modell_ID")
        self._kiserletek = None

    def kiserletek(self, parositas_id: str) -> pd.DataFrame:
        """Egy párosítás éltartam-mérései (Kiserletek lap): vc_m_min, f_mm_ford, ap_mm, T_min (hiánytalan sorok)."""
        if self._kiserletek is None:
            k = pd.read_excel(self.utvonal, sheet_name="Kiserletek")
            self._kiserletek = k.dropna(subset=["vc_m_min", "f_mm_ford", "ap_mm", "T_min"])
        return self._kiserletek[self._kiserletek["Parositas_ID"] == parositas_id][
            ["vc_m_min", "f_mm_ford", "ap_mm", "T_min"]].astype(float).reset_index(drop=True)

    def _burok(self, modell, parositas_id: str):
        """A mérési pontok log-térbeli konvex burka (B2): kiterjesztett Taylornál (ln vc, ln f, ln ap), Coldingnál
        (ln he, ln vc). None, ha a párosításhoz nincs (elég) mérés – pl. az irodalmi modelleknél."""
        from .modellek import Burok
        k = self.kiserletek(parositas_id)
        if len(k) < 3:
            return None
        try:
            if modell.tipus == "colding":
                return Burok.pontokbol(he=modell.he(k["f_mm_ford"].to_numpy(), k["ap_mm"].to_numpy()),
                                       vc=k["vc_m_min"].to_numpy())
            return Burok.pontokbol(vc=k["vc_m_min"].to_numpy(), f=k["f_mm_ford"].to_numpy(), ap=k["ap_mm"].to_numpy())
        except Exception as hiba:                     # pl. egy síkba eső pontok (QhullError)
            warnings.warn(f"{parositas_id}: a mérési pontok konvex burka nem állítható elő ({hiba}).")
            return None

    def osszefoglalo(self) -> pd.DataFrame:
        """Modellenként: párosítás, teljesség (Taylor / erő / Ra)."""
        sorok = []
        for mid, m in self.modell.iterrows():
            p = self.parositas.loc[m["Parositas_ID"]]
            a = self.anyag.loc[p["Anyag_ID"]]
            l = self.lapka.loc[p["Lapka_ID"]]
            teljes_taylor = all(_szam(m[k]) is not None for k in ("Cv", "m", "yv", "xv"))
            sorok.append({
                "Modell_ID": mid, "Parositas_ID": m["Parositas_ID"], "Eredet": m["Eredet"],
                "modelltipus": _tipus(m),
                "Anyag": a["Szabvanyos_jel"], "Lapka": f'{l["ISO_kod"]} {l["Minoseg"]}',
                "teljes_Taylor": teljes_taylor,
                "Kienzle": _szam(m["kc11_Nmm2"]) is not None,
                "r_eps": _szam(l["r_eps_mm"]) is not None,
                "Ra_illesztett": all(_szam(m[k]) is not None for k in ("Ra_b0", "Ra_b1", "Ra_b2", "Ra_b3")),
            })
        return pd.DataFrame(sorok).set_index("Modell_ID")

    def szerszam(self, modell_id: str, kappa_r_alap: float = 90.0) -> Szerszam:
        m = self.modell.loc[modell_id]
        p = self.parositas.loc[m["Parositas_ID"]]
        l = self.lapka.loc[p["Lapka_ID"]]

        tart = Tartomany(*(_szam(m[k]) for k in ("vc_min", "vc_max", "f_min", "f_max", "ap_min", "ap_max")))
        tipus = _tipus(m)
        if tipus == "taylor_egyszeru":
            # T^m = C / vc; csak a rögzített f_ref, ap_ref mellett (a tartomány f_min = f_max, ap_min = ap_max)
            taylor = EgyszeruTaylor(C=_szam(m["Cv"]), m=_szam(m["m"]), tartomany=tart,
                                    vb_krit=_szam(m["VB_krit_mm"]), azonosito=modell_id)
        elif tipus == "taylor_kiterjesztett":
            taylor = TaylorModell(Cv=_szam(m["Cv"]), m=_szam(m["m"]), yv=_szam(m["yv"]) or 0.0,
                                  xv=_szam(m["xv"]) or 0.0, tartomany=tart,
                                  vb_krit=_szam(m["VB_krit_mm"]), azonosito=modell_id)
            if _szam(m["yv"]) is None or _szam(m["xv"]) is None:
                warnings.warn(f"{modell_id}: hiányos Taylor-modell (yv/xv nincs) – csak a mért f, ap mellett érvényes.")
        elif tipus == "colding":
            # Colding: a he a szerszámgeometriától függ (rε a lapkából, κr a párosításból); érvényesség a vc–he síkon
            r_eps_c, kappa_c = _szam(l["r_eps_mm"]), _szam(p["kappa_r_deg"])
            allandok = [_szam(m.get(f"colding_{k}")) for k in ("K", "H", "M", "N0", "L")]
            if None in allandok or r_eps_c is None or kappa_c is None:
                raise ValueError(f"{modell_id}: a Colding-modellhez a K, H, M, N0, L állandók, a lapka rε-ja és a "
                                 "párosítás κr-ja szükséges.")
            taylor = ColdingModell(*allandok, r_eps=r_eps_c, kappa_r_deg=kappa_c,
                                   tartomany=Tartomany(_szam(m["vc_min"]), _szam(m["vc_max"]), None, None,
                                                       _szam(m["ap_min"]), _szam(m["ap_max"])),
                                   he_min=_szam(m.get("he_min_mm")), he_max=_szam(m.get("he_max_mm")),
                                   vb_krit=_szam(m["VB_krit_mm"]), azonosito=modell_id)
        else:
            raise ValueError(f"{modell_id}: ismeretlen modelltípus: {tipus!r}")
        if tipus != "taylor_egyszeru":                # az egyszerű Taylor egyetlen (f, ap) pontban érvényes: nincs burok
            taylor.burok = self._burok(taylor, m["Parositas_ID"])
        if tipus == "colding":
            k = self.kiserletek(m["Parositas_ID"])
            taylor.ap_mert_min = float(k["ap_mm"].min()) if len(k) else None

        ero = None
        if _szam(m["kc11_Nmm2"]) is not None and _szam(m["mc"]) is not None:
            kappa = _szam(p["kappa_r_deg"])
            if kappa is None:
                warnings.warn(f"{modell_id}: κr nincs megadva, {kappa_r_alap}° feltételezve.")
                kappa = kappa_r_alap
            # homlokszög-korrekció csak akkor, ha ismert, milyen γ-ra érvényes kc1.1
            gamma_ref = _szam(m.get("gamma_ref_deg"))
            gamma = _szam(p["gamma_deg"])
            if gamma_ref is None:
                gamma = gamma_ref = 0.0
            elif gamma is None:
                warnings.warn(f"{modell_id}: γ nincs megadva, homlokszög-korrekció nélkül.")
                gamma = gamma_ref
            ero = KienzleModell(kc11=_szam(m["kc11_Nmm2"]), mc=_szam(m["mc"]), kappa_r_deg=kappa,
                                gamma_deg=gamma, gamma_ref_deg=gamma_ref)

        r_eps = _szam(l["r_eps_mm"])
        geo = GeometriaiRa(r_eps) if r_eps is not None else None
        ra = geo
        if all(_szam(m[k]) is not None for k in ("Ra_b0", "Ra_b1", "Ra_b2", "Ra_b3")):
            ra = IllesztettRa(_szam(m["Ra_b0"]), _szam(m["Ra_b1"]), _szam(m["Ra_b2"]), _szam(m["Ra_b3"]),
                              tartomany=tart, tartalek=geo)

        ablak = ForgacstoresiAblak(f_also=_szam(l["f_min_ajanlott"]), f_felso=_szam(l["f_max_ajanlott"]))
        return Szerszam(eltartam=taylor, ero=ero, ra=ra, ablak=ablak, nev=f"{modell_id} / {m['Parositas_ID']}")


    def gazdasagi_alap(self) -> Gazdasagi:
        """A Gazdasagi munkalap képlettel számolt alapértékei (K_M, K_S, t_cs, t_mell)."""
        g = pd.read_excel(self.utvonal, sheet_name="Gazdasagi", header=None, usecols="A:B")
        ertek = {str(a).split(" (")[0].split(" =")[0].strip(): b for a, b in g.itertuples(index=False)}
        return Gazdasagi(K_M=float(ertek["K_M"]), K_S=float(ertek["K_S"]),
                         t_cs=float(ertek["Szerszámcsere-idő"]), t_mell=float(ertek["Mellékidő darabonként"]))


    def katalogus_referencia(self, modell_id: str):
        """(vc_ref, f_ref) a Referencia lapról, vagy (None, None), ha nincs."""
        pid = self.modell.loc[modell_id, "Parositas_ID"]
        if pid not in self.referencia_lap.index:
            return None, None
        r = self.referencia_lap.loc[pid]
        return _szam(r["vc_ref"]), _szam(r["f_ref"])
