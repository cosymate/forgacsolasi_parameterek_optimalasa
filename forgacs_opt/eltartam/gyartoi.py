"""Gyártói adatok a programban (D-terv D.12): katalógus-pontforrás, korrekciók, korlátok – az importált CSV-kből.

A gyártói adat a felhasználó SAJÁT pontjai mellé kerül, nem helyettesíti őket: (a) kiinduló / kiegészítő pontforrás,
(b) korlátforrás (lapka-ablak, Kienzle-pár, fúrási vc-ablak), (c) példa és validáció. Hatókör: acél (ISO P).

Ellenőrzöttség (forráselv): ha a „felhasznalo_ellenorizte” oszlop nem üres, a sor „ellenőrzött”; a többi betölthető,
de jelölt („⚠ forrásoldalon nem ellenőrzött”). A „GYANÚS” megjegyzésű sor alapból nem használt.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .pontok import KATALOGUS, SZARMAZTATOTT, SZARMAZTATOTT_SULY, korrekcios_szorzo, pont

ALAP_MAPPA = Path("adat/gyartoi")
ALAP_XLSX = Path("adat/gyartoi_adatok.xlsx")

# anyag-segítség a szűréshez (D.12/3): a felhasználó anyagához tartozó gyártói anyagcsoportok
ANYAG_SEGITSEG = {"C45": {"Sandvik": "MC P1.2 / CMC 01.2", "Seco": "SMG P4"},
                  "C45E": {"Sandvik": "MC P1.2 / CMC 01.2", "Seco": "SMG P4"},
                  "42CrMo4": {"Sandvik": "MC P2.5 / CMC 02.2", "Seco": "SMG P5"}}


def _ures(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() in ("", "nan", "–")


def _szam(x) -> Optional[float]:
    if _ures(x):
        return None
    try:
        return float(str(x).replace(",", "."))
    except ValueError:
        return None


class Gyartoi:
    """Az importált gyártói adatok (adat/gyartoi/*.csv)."""

    def __init__(self, mappa: Path = ALAP_MAPPA):
        self.mappa = Path(mappa)
        if not (self.mappa / "meta.json").exists():
            raise FileNotFoundError(f"Nincs importált gyártói adat a(z) {self.mappa} mappában – futtassa: "
                                    "python -m forgacs_opt.gyartoi_import")
        self.meta = json.loads((self.mappa / "meta.json").read_text(encoding="utf-8"))
        olv = lambda n: pd.read_csv(self.mappa / f"{n}.csv", encoding="utf-8", dtype=str)
        self.forrasok = olv("forrasok")
        self.vc_f = olv("vc_f_pontok")
        self.kienzle = olv("kienzle")
        self.korlatok = olv("korlatok")
        self.furas = olv("furas_vc_ablak")
        self.maras_ae = olv("maras_ae")
        self.c45 = olv("c45_pontkeszlet")
        self._korr = olv("eltartam_korrekcio")
        self._kem = olv("kemenyseg_korrekcio")
        for t in (self.vc_f, self.kienzle, self.korlatok, self.furas):
            t["ellenorzott"] = [not _ures(x) for x in t.get("felhasznalo_ellenorizte", pd.Series([None] * len(t)))]
        self.vc_f["hasznal"] = ~self.vc_f["megjegyzes"].fillna("").str.upper().str.contains("GYANÚS")

    # ------------------------------------------------------------------ frissesség
    def friss(self, xlsx: Path = ALAP_XLSX) -> Optional[bool]:
        """Az import az xlsx aktuális tartalmához tartozik-e (None, ha az xlsx nincs meg)."""
        from ..gyartoi_import import sha256
        return None if not Path(xlsx).exists() else sha256(xlsx) == self.meta["sha256"]

    # ------------------------------------------------------------------ korrekciók
    def eltartam_korrekcio(self) -> Dict[float, float]:
        """Sandvik éltartam-korrekció (S2 H 71 = S1 18. o.): T [min] → vc-szorzó, 15 min = 1."""
        return {float(t): float(k) for t, k in zip(self._korr["T"], self._korr["k"])}

    def kemenyseg_szorzo(self, HB: float, HB_ref: Optional[float] = None) -> float:
        """Sandvik keménységi korrekció (S2 H 72): a vc-szorzó a tényleges HB-hez; lépcsők között ln k – ln HB-ben
        lineárisan. A tábla referenciája 180 HB (P2); más referenciájú sorhoz a hányados: k(HB)/k(HB_ref)."""
        tabla = {float(h): float(k) for h, k in zip(self._kem["HB"], self._kem["szorzo"])}
        k = float(korrekcios_szorzo(HB, tabla))
        return k if HB_ref is None else k / float(korrekcios_szorzo(HB_ref, tabla))

    def maras_ae_szorzo(self, ae_DC_pct) -> float:
        """Seco (S7 940. o. = 938): azonos éltartamú sebességszorzó a fogásszélesség (ae/DC, %) szerint, lineárisan."""
        x = self.maras_ae["ae_DC_pct"].astype(float).to_numpy()
        y = self.maras_ae["szorzo"].astype(float).to_numpy()
        i = np.argsort(x)
        return float(np.interp(ae_DC_pct, x[i], y[i]))

    # ------------------------------------------------------------------ katalógus-sorok
    def szures(self, gyarto=None, anyagcsoport=None, lapka=None, minoseg=None, csak_ellenorzott=False) -> pd.DataFrame:
        t = self.vc_f
        for oszl, ertek in (("gyarto", gyarto), ("anyagcsoport", anyagcsoport), ("lapka", lapka), ("minoseg", minoseg)):
            if ertek is not None:
                t = t[t[oszl] == ertek]
        if csak_ellenorzott:
            t = t[t["ellenorzott"]]
        return t

    def lehetosegek(self, oszlop: str, **szuro) -> List[str]:
        return sorted(self.szures(**szuro)[oszlop].dropna().unique().tolist())

    def forras_leiras(self, forras_id: str, pdf_oldal=None, nyomtatott=None) -> str:
        sor = self.forrasok[self.forrasok["forras_id"] == forras_id]
        cim = f"{sor['gyarto'].iloc[0]}: {sor['cim'].iloc[0]} ({sor['kiadas'].iloc[0]})" if len(sor) else forras_id
        oldal = ""
        if not _ures(pdf_oldal):
            oldal = f", {pdf_oldal}. o." + (f" (nyomt. {nyomtatott})" if not _ures(nyomtatott) and
                                              str(nyomtatott) != str(pdf_oldal) else "")
        return f"{forras_id} – {cim}{oldal}"

    def sorok_pontokka(self, sorok: pd.DataFrame, ap: Optional[float] = None, kappa_r: float = 95.0,
                       kiterjesztes: bool = False, T_ertekek=None, HB: Optional[float] = None,
                       HB_ref: Optional[float] = None, szarmaztatott_suly: float = SZARMAZTATOTT_SULY) -> Tuple[List[Dict], List[str]]:
        """Kiválasztott katalógussorok → ponttábla-pontok (forras = katalogus, T = T_ref) + üzenetek.
        - ap hiányában (Sandvik általános ajánlás) a feladat ap-ja, jelölve;
        - „hex≈fn” megadásnál f = hex (κr 90–95°-nál pontos; más κr-nél figyelmeztetés);
        - kiterjesztes: a korrekciós táblával további (vc_T, T) pontok – JELÖLT FELTEVÉS (D.12/3/4);
        - HB: keménységi igazítás (vc × szorzó) a sor referencia-keménységéhez képest."""
        pontok, uzenet = [], []
        korr = self.eltartam_korrekcio() if kiterjesztes else None
        for _, s in sorok.iterrows():
            if not bool(s.get("hasznal", True)):
                uzenet.append(f"A(z) {s['sor']}. sor kihagyva (GYANÚS megjegyzés).")
                continue
            vc, f, T_ref = float(s["vc"]), float(s["f"]), float(s["T_ref"])
            ap_s = _szam(s.get("ap"))
            if ap_s is None:
                if ap is None:
                    raise ValueError(f"A(z) {s['sor']}. katalógussorban nincs ap, és a feladat sem adja meg.")
                ap_s = ap
                uzenet.append(f"A(z) {s['sor']}. sorban nincs ap – a feladat értéke ({ap:g} mm) használva.".replace(".", ","))
            if str(s.get("f_megadas", "")).startswith("hex") and not (89.0 <= kappa_r <= 96.0):
                uzenet.append(f"A(z) {s['sor']}. sor előtolása h_ex-ként adott; κr = {kappa_r:g}° mellett f ≠ h_ex.")
            if HB is not None:
                ref = HB_ref or _szam(str(s.get("kemenyseg", "")).replace("HB", "").split(";")[0])
                if ref is not None:
                    vc *= self.kemenyseg_szorzo(HB, ref)
                else:
                    uzenet.append(f"A(z) {s['sor']}. sor referencia-keménysége HB-ben nem ismert (pl. Seco: Rm) – "
                                  "keménységi igazítás nélkül.")
            eredeti = self.forras_leiras(s["forras_id"], s.get("pdf_oldal"), s.get("nyomtatott_oldal")) + \
                f", {s.get('lapka', '')} {s.get('minoseg', '')}"
            jel = "" if s["ellenorzott"] else "⚠ forrásoldalon nem ellenőrzött"
            pontok.append(pont({"vc": vc, "f": f, "ap": ap_s}, T_ref, KATALOGUS, eredeti, megjegyzes=jel))
            if korr:
                k_ref = float(korrekcios_szorzo(T_ref, korr))
                for T in (T_ertekek or sorted(korr)):
                    if abs(T - T_ref) < 1e-9:
                        continue
                    k = float(korrekcios_szorzo(T, korr))
                    pontok.append(pont({"vc": vc * k / k_ref, "f": f, "ap": ap_s}, T, SZARMAZTATOTT,
                                       f"{eredeti} × {k:.3f}/{k_ref:.3f}".replace(".", ","), suly=szarmaztatott_suly,
                                       megjegyzes="SZÁRMAZTATOTT – feltevés: a Sandvik-féle éltartam-korrekció (egyetlen "
                                                  "táblázat minden anyagra és lapkára, m ≈ 0,26) erre a lapkára is érvényes"))
        if korr:
            uzenet.append("Éltartam-kiterjesztés: a Sandvik-féle éltartam-korrekció (egyetlen táblázat minden anyagra és "
                          "lapkára, m ≈ 0,26) erre a lapkára is érvényesnek feltételezve.")
        return pontok, uzenet

    # ------------------------------------------------------------------ korlátok
    def kienzle_par(self, gyarto: str, anyagcsoport: Optional[str] = None) -> Optional[Tuple[float, float, str]]:
        """(kc11, mc, forrás) – a Kienzle-állandók PÁRBAN, egy sorból; mc nélküli sor nem választható."""
        t = self.kienzle[self.kienzle["gyarto"] == gyarto]
        if anyagcsoport is not None:
            t = t[t["anyagcsoport"].str.contains(anyagcsoport.split("/")[0].strip(), regex=False)]
        t = t[[_szam(x) is not None for x in t["mc"]]]
        if not len(t):
            return None
        s = t.iloc[0]
        return float(s["kc11"]), float(s["mc"]), f"{s['forras_id']}, {s['oldal']}. o.: {s['anyagcsoport']}"

    def lapka_ablak(self, lapka: str) -> Optional[Dict]:
        """A lapka (forgácstörő) ajánlott ap/f-ablaka, ha szerepel (pl. „CNMG120408-M3” → Seco „-M3 forgácstörő”)."""
        norm = lambda x: str(x).replace(" ", "").upper()
        for _, s in self.korlatok.iterrows():
            tetel = str(s["tetel"])
            elso = tetel.split(" ")[0]
            # (a) a teljes lapkakód egyezik (pl. „CNMG 12 04 08-WF”); (b) forgácstörőre szóló ablak („-M3 forgácstörő …”):
            # a lapkakód ezzel az utótaggal végződik
            pontos = norm(lapka) == norm(elso) or norm(lapka) == norm(tetel.split(" (")[0])
            utotag = elso.startswith("-") and norm(lapka).endswith(norm(elso))
            if pontos or utotag:
                return {"ap_min": _szam(s["ap_min"]), "ap_max": _szam(s["ap_max"]), "f_min": _szam(s["f_min"]),
                        "f_max": _szam(s["f_max"]), "forras": f"{s['forras_id']}, {s['oldal']}. o.: {tetel}",
                        "ellenorzott": bool(s["ellenorzott"])}
        return None

    def furas_vc_ablak(self) -> List[Dict]:
        return [{"tetel": s["tetel"], "vc_min": _szam(s["vc_min"]), "vc_max": _szam(s["vc_max"]),
                 "forras": f"{s['forras_id']}, {s['oldal']}. o."} for _, s in self.furas.iterrows()]

    # ------------------------------------------------------------------ példa
    def c45_pontok(self) -> List[Dict]:
        """A C45_pontkeszlet (D.12/7): 3 közvetlen Seco-pont (15 min) + 6 származtatott (Sandvik-korrekció)."""
        ki = []
        for _, s in self.c45.iterrows():
            szarm = "SZÁRMAZTATOTT" in str(s.get("megjegyzes", ""))
            ki.append(pont({"vc": float(s["vc"]), "f": float(s["f"]), "ap": float(s["ap"])}, float(s["T"]),
                           SZARMAZTATOTT if szarm else KATALOGUS, str(s["eredeti"]),
                           suly=1.0, megjegyzes=str(s.get("megjegyzes", ""))))
        return ki
