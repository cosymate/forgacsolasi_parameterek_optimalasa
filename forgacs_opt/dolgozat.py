"""A dolgozatba szánt ábrák és táblázatok mentése egységes helyre és formában (B7).

    eredmenyek/dolgozat/<azonosito>.png|pdf      – ábrák (abrak.mentes)
    eredmenyek/dolgozat/<azonosito>.csv|xlsx     – táblázatok (csv: pontosvessző, tizedesvessző; xlsx: számként)
    eredmenyek/dolgozat/JEGYZEK.md               – melyik ábra/táblázat melyik fejezethez, milyen adatból, milyen
                                                   paraméterekkel (a jegyzek.json-ból generálva; minden szkript a
                                                   saját bejegyzéseit frissíti, a többit meghagyja)
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

MAPPA = Path("eredmenyek/dolgozat")

FEJEZETEK = {
    1: "1. Irodalom és MI-módszerek",
    2: "2. Szerszáméltartam- és célfüggvény-variánsok",
    3: "3. Technológiai és matematikai modell",
    4: "4–5. Be- és kimenetek, rendszerterv",
    6: "6. Program",
    7: "7. Tesztelés és validáció",
    8: "8. Hatékonyságnövelés (referenciák, ToolGuide)",
}


def tabla_mentes(t: pd.DataFrame, azonosito: str, index: bool = False) -> Path:
    """Táblázat csv-ben (magyar Excelhez: ; elválasztó, tizedesvessző) és xlsx-ben."""
    MAPPA.mkdir(parents=True, exist_ok=True)
    utvonal = MAPPA / f"{azonosito}.csv"
    t.to_csv(utvonal, index=index, sep=";", decimal=",", encoding="utf-8-sig")
    t.to_excel(MAPPA / f"{azonosito}.xlsx", index=index)
    return utvonal


def abra_ut(azonosito: str) -> str:
    """Az ábra fájlneve kiterjesztés nélkül (az abrak.mentes png-t és pdf-et is ír)."""
    MAPPA.mkdir(parents=True, exist_ok=True)
    return str(MAPPA / azonosito)


def jegyzek(azonosito: str, fejezet: int, cim: str, leiras: str, forras: str, parameterek: str, szkript: str):
    """Egy ábra/táblázat bejegyzése (felülírja az azonos azonosítójút), majd a JEGYZEK.md újragenerálása."""
    MAPPA.mkdir(parents=True, exist_ok=True)
    jf = MAPPA / "jegyzek.json"
    adat = json.loads(jf.read_text(encoding="utf-8")) if jf.exists() else {}
    adat[azonosito] = {"fejezet": fejezet, "cim": cim, "leiras": leiras, "forras": forras,
                       "parameterek": parameterek, "szkript": szkript, "datum": date.today().isoformat()}
    jf.write_text(json.dumps(adat, ensure_ascii=False, indent=1), encoding="utf-8")

    sorok = ["# Jegyzék – a dolgozat ábrái és táblázatai", "",
             "Automatikusan generált (`forgacs_opt/dolgozat.py`); kézzel ne szerkeszd – a szkript újrafuttatása felülírja.",
             "Fájlok: ábrák `.png` + `.pdf`, táblázatok `.csv` (; és tizedesvessző) + `.xlsx`.", ""]
    for fej in sorted({v["fejezet"] for v in adat.values()}):
        sorok += [f"## {FEJEZETEK.get(fej, fej)}", ""]
        for az, v in sorted(adat.items()):
            if v["fejezet"] != fej:
                continue
            sorok += [f"### `{az}` – {v['cim']}", "", v["leiras"], "",
                      f"- Adat: {v['forras']}", f"- Paraméterek: {v['parameterek']}",
                      f"- Előállítja: `{v['szkript']}` ({v['datum']})", ""]
    (MAPPA / "JEGYZEK.md").write_text("\n".join(sorok), encoding="utf-8")
