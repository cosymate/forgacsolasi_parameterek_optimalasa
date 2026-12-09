"""Gyártói adatok importálása (D-terv D.12/1): `adat/gyartoi_adatok.xlsx` → verziózott CSV-k az `adat/gyartoi/` mappában.

    python -m forgacs_opt.gyartoi_import [xlsx] [kimeneti mappa]

A program futás közben NEM nyitja meg az Excelt: ezeket a CSV-ket olvassa (forgacs_opt.eltartam.gyartoi). Ha az xlsx
változik (pl. a felhasználó kitölti a „Felhasználó ellenőrizte” oszlopot), az importot újra kell futtatni – a
`meta.json` a forrásfájl SHA-256 lenyomatát tárolja, ez alapján a program jelzi az elavult importot.

Az oszlopokat FEJLÉCNÉV szerint keresi (nem betű szerint); a fejlécsort a kulcsfejléc első előfordulása adja. A tábla
az első olyan sornál véget ér, amelynek kulcsoszlopa üres vagy nem illeszkedik a várt mintára (a táblák alatti
összevető és számpélda-blokkok így kimaradnak). A képletcellákat a gyorsítótárazott értékükkel olvassa (data_only).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ALAP_XLSX = Path("adat/gyartoi_adatok.xlsx")
ALAP_MAPPA = Path("adat/gyartoi")

SZAM = r"^-?\d+(\.\d+)?$"
FORRAS_ID = r"^[SW]\d+$"

# tábla: (munkalap, kulcsfejléc, a kulcs mintája, hányadik előfordulás, {fejléc-előtag: belső név})
TABLAK = {
    "forrasok": ("Forrasok", "ID", FORRAS_ID, 1, {
        "ID": "forras_id", "Gyártó": "gyarto", "Cím": "cim", "Kiadás": "kiadas", "Fájlnév": "fajlnev",
        "Felhasznált oldalak": "oldalak", "Tartalom": "tartalom"}),
    "eltartam_korrekcio": ("Eltartam_korrekcio", "T, min", SZAM, 1, {
        "T, min": "T", "Szorzó k – S1": "k_S1", "Szorzó k – S2": "k", "Felhasználó ellenőrizte": "felhasznalo_ellenorizte",
        "Megjegyzés": "megjegyzes"}),
    "kemenyseg_korrekcio": ("Kemenyseg_korrekcio", "Eltérés, HB", SZAM, 1, {
        "Eltérés, HB": "elteres_HB", "Tényleges HB": "HB", "vc-szorzó": "szorzo",
        "Felhasználó ellenőrizte": "felhasznalo_ellenorizte"}),
    "vc_f_pontok": ("vc_f_pontok", "Sor", SZAM, 1, {
        "Sor": "sor", "Forrás": "forras_id", "PDF-oldal": "pdf_oldal", "Nyomtatott": "nyomtatott_oldal",
        "Gyártó": "gyarto", "Anyagcsoport": "anyagcsoport", "Referenciaanyag": "referencia",
        "Keménység": "kemenyseg", "Lapka": "lapka", "Lapkaminőség": "minoseg", "ap, mm": "ap", "f, mm/ford": "f",
        "f megadása": "f_megadas", "vc, m/min": "vc", "T_ref, min": "T_ref", "Hűtés": "hutes",
        "Claude-ellenőrzés": "claude_ellenorzes", "Felhasználó ellenőrizte": "felhasznalo_ellenorizte",
        "Megjegyzés": "megjegyzes"}),
    "kienzle": ("Kienzle", "Forrás", FORRAS_ID, 1, {
        "Forrás": "forras_id", "Oldal": "oldal", "Gyártó": "gyarto", "Anyagcsoport": "anyagcsoport",
        "Referenciaanyag": "referencia", "Keménység": "kemenyseg", "kc1": "kc11", "mc": "mc",
        "Claude-ellenőrzés": "claude_ellenorzes", "Felhasználó ellenőrizte": "felhasznalo_ellenorizte"}),
    "korlatok": ("Korlatok", "Forrás", FORRAS_ID, 1, {
        "Forrás": "forras_id", "Oldal": "oldal", "Gyártó": "gyarto", "Tétel": "tetel", "ap ajánlott": "ap_ajanlott",
        "ap min": "ap_min", "ap max": "ap_max", "f ajánlott": "f_ajanlott", "f min": "f_min", "f max": "f_max",
        "Claude-ellenőrzés": "claude_ellenorzes", "Felhasználó ellenőrizte": "felhasznalo_ellenorizte",
        "Megjegyzés": "megjegyzes"}),
    "furas_vc_ablak": ("Korlatok", "Forrás", FORRAS_ID, 2, {
        "Forrás": "forras_id", "Oldal": "oldal", "Gyártó": "gyarto", "Tétel": "tetel", "vc min": "vc_min",
        "vc kezdő": "vc_kezdo", "vc max": "vc_max", "Anyag": "anyag", "HB": "HB",
        "Claude-ellenőrzés": "claude_ellenorzes", "Felhasználó ellenőrizte": "felhasznalo_ellenorizte",
        "Megjegyzés": "megjegyzes"}),
    "maras_ae": ("Maras_ae_korrekcio", "ae/DC, %", SZAM, 1, {
        "ae/DC, %": "ae_DC_pct", "Sebességszorzó": "szorzo", "Felhasználó ellenőrizte": "felhasznalo_ellenorizte",
        "Megjegyzés": "megjegyzes"}),
    "c45_pontkeszlet": ("C45_pontkeszlet", "#", SZAM, 1, {
        "#": "sor", "vc, m/min": "vc", "f, mm/ford": "f", "ap, mm": "ap", "T, min": "T", "forras": "forras",
        "eredeti": "eredeti", "Megjegyzés": "megjegyzes"}),
}


def _szoveg(x):
    return "" if x is None else str(x).strip()


def _tabla(ws, kulcs_fejlec, minta, elofordulas, oszlopok):
    sorok = list(ws.iter_rows(values_only=True))
    talalat = [i for i, r in enumerate(sorok) if r and _szoveg(r[0]) == kulcs_fejlec]
    if len(talalat) < elofordulas:
        raise ValueError(f"{ws.title}: a(z) „{kulcs_fejlec}” fejléc ({elofordulas}. előfordulás) nem található.")
    fej = [_szoveg(x) for x in sorok[talalat[elofordulas - 1]]]
    hely = {}
    for elotag, nev in oszlopok.items():
        for j, h in enumerate(fej):
            if h.startswith(elotag) and j not in hely.values():
                hely[nev] = j
                break
    if "kulcs" in hely:
        del hely["kulcs"]
    kulcs_j = 0
    adat = []
    for r in sorok[talalat[elofordulas - 1] + 1:]:
        k = _szoveg(r[kulcs_j] if r else None)
        if not k or not re.match(minta, k):
            break
        adat.append({nev: (r[j] if j < len(r) else None) for nev, j in hely.items()})
    return pd.DataFrame(adat, columns=list(hely))


def kemenyseg_referencia(ws) -> float:
    for r in ws.iter_rows(values_only=True):
        for j, x in enumerate(r):
            if _szoveg(x).startswith("Referencia HB") and j + 1 < len(r) and r[j + 1] is not None:
                return float(r[j + 1])
    return 180.0


def sha256(fajl: Path) -> str:
    return hashlib.sha256(Path(fajl).read_bytes()).hexdigest()


def importal(xlsx: Path = ALAP_XLSX, mappa: Path = ALAP_MAPPA) -> dict:
    import openpyxl
    xlsx, mappa = Path(xlsx), Path(mappa)
    wb = openpyxl.load_workbook(xlsx, data_only=True, read_only=True)
    mappa.mkdir(parents=True, exist_ok=True)
    sorok = {}
    for nev, (lap, kulcs, minta, elo, oszl) in TABLAK.items():
        t = _tabla(wb[lap], kulcs, minta, elo, oszl)
        t.to_csv(mappa / f"{nev}.csv", index=False, encoding="utf-8")
        sorok[nev] = len(t)
    meta = {"forras_fajl": str(xlsx).replace("\\", "/"), "sha256": sha256(xlsx), "importalva": date.today().isoformat(),
            "sorok": sorok, "kemenyseg_referencia_HB": kemenyseg_referencia(wb["Kemenyseg_korrekcio"])}
    (mappa / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


if __name__ == "__main__":
    a = sys.argv[1:]
    m = importal(Path(a[0]) if a else ALAP_XLSX, Path(a[1]) if len(a) > 1 else ALAP_MAPPA)
    print(json.dumps(m, ensure_ascii=False, indent=1))
