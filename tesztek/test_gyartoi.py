"""D2b – gyártói import és katalógus-segéd (D.12/8)."""
import shutil

import numpy as np
import pytest

from forgacs_opt.eltartam.gyartoi import Gyartoi
from forgacs_opt.gyartoi_import import importal, sha256


@pytest.fixture(scope="module")
def gy():
    return Gyartoi()


def test_import_sorszam_es_hash(gy, tmp_path):
    assert gy.meta["sorok"]["vc_f_pontok"] == 136 and len(gy.vc_f) == 136
    assert gy.meta["sorok"]["c45_pontkeszlet"] == 9
    assert gy.friss() is True, "Az adat/gyartoi CSV-k elavultak – futtassa: python -m forgacs_opt.gyartoi_import"
    # újraimportálás ideiglenes mappába: ugyanaz
    meta = importal("adat/gyartoi_adatok.xlsx", tmp_path)
    assert meta["sha256"] == sha256("adat/gyartoi_adatok.xlsx") and meta["sorok"] == gy.meta["sorok"]


def test_fejlecnev_alapu_kereses_oszlopcserevel(tmp_path):
    """Oszlopcserés teszt-xlsx: a fejlécnév szerinti keresés miatt ugyanaz jön ki."""
    import openpyxl
    forras = tmp_path / "gy.xlsx"
    shutil.copy("adat/gyartoi_adatok.xlsx", forras)
    wb = openpyxl.load_workbook(forras)
    ws = wb["Maras_ae_korrekcio"]
    for r in range(1, ws.max_row + 1):                           # az első két oszlop cseréje a fejléc alatt is
        if ws.cell(r, 1).value in ("ae/DC, %",) or isinstance(ws.cell(r, 1).value, (int, float)):
            a, b = ws.cell(r, 1).value, ws.cell(r, 2).value
            ws.cell(r, 1).value, ws.cell(r, 2).value = b, a
    wb.save(forras)
    with pytest.raises(ValueError):          # a kulcsfejléc már nem az első oszlopban van → érthető hiba
        importal(forras, tmp_path / "ki")


def test_forras_szampeldak(gy):
    k = gy.eltartam_korrekcio()
    assert 225 * k[20.0] == pytest.approx(209.25)                                         # S2 H 71
    assert 415 * gy.kemenyseg_szorzo(280) == pytest.approx(278.05)                        # S2 H 75
    T = np.array(sorted(k)); m = -np.polyfit(np.log(T), np.log([k[t] for t in T]), 1)[0]
    assert m == pytest.approx(0.2584, abs=5e-4)
    assert gy.maras_ae_szorzo(20) == pytest.approx(1.35) and gy.maras_ae_szorzo(25) == pytest.approx(1.325)


def test_katalogus_seged_szures_es_pontok(gy):
    sorok = gy.szures(gyarto="Seco", lapka="CNMG120408-M3", minoseg="TP2501")
    assert sorted(sorok["vc"].astype(float)) == [330.0, 375.0, 435.0]
    p, u = gy.sorok_pontokka(sorok)
    assert len(p) == 3 and all(x["forras"] == "katalógus" and x["T"] == 15.0 for x in p)   # D5: címke
    assert all("⚠" in x["megjegyzes"] for x in p)                       # még nincs felhasználói ellenőrzés
    p2, u2 = gy.sorok_pontokka(sorok.iloc[[1]], kiterjesztes=True)
    assert len(p2) == 7 and any("feltételezve" in s for s in u2)
    assert [x for x in p2 if x["T"] == 60.0][0]["vc"] == pytest.approx(375 * 0.70)
    # a T_ref = 10 min-es (Jetstream) sorból a 15 min-es pont: vc_10 / 1,11
    j = gy.szures(gyarto="Seco", lapka="CNMG120408-MF4", minoseg="TP25")
    j = j[j["f"].astype(float) == 0.3]
    p3, _ = gy.sorok_pontokka(j, kiterjesztes=True, T_ertekek=[15.0])
    assert p3[1]["vc"] == pytest.approx(315.0 / 1.11)


def test_gyanus_sor_kizarva_es_ap_potlas(gy):
    s = gy.szures(gyarto="Sandvik", anyagcsoport="MC P1.2 / CMC 01.2", minoseg="CT5015")
    assert len(s) == 3 and not s["hasznal"].any()
    p, u = gy.sorok_pontokka(s)
    assert p == [] and all("GYANÚS" in x for x in u)
    s2 = gy.szures(gyarto="Sandvik", anyagcsoport="MC P1.2 / CMC 01.2", minoseg="GC4315")
    with pytest.raises(ValueError, match="nincs ap"):
        gy.sorok_pontokka(s2)
    p, u = gy.sorok_pontokka(s2, ap=2.5)
    assert all(x["ap"] == 2.5 for x in p) and any("nincs ap" in x for x in u)


def test_korlatok_es_kienzle(gy):
    assert gy.kienzle_par("Seco", "SMG P4")[:2] == (2000.0, 0.15)
    assert gy.kienzle_par("Sandvik", "MC P1.2")[:2] == (1600.0, 0.25)                     # mc-s sor (S4)
    a = gy.lapka_ablak("CNMG120408-M3")
    assert (a["f_min"], a["f_max"], a["ap_max"]) == (0.12, 0.6, 4.0)
    assert gy.lapka_ablak("XYZ123") is None
    assert gy.lapka_ablak("CNMG 12 04 04-WF") is None                                   # nem a 08-as WF ablaka!
    assert gy.lapka_ablak("CNMG 12 04 08-WF")["f_max"] == 0.5
    assert gy.lapka_ablak("CNMG120408-PM")["ap_max"] == 5.5
    assert gy.furas_vc_ablak()[0]["vc_min"] == 88.0
    p = gy.c45_pontok()
    assert len(p) == 9 and sum(x["forras"] == "katalógus" for x in p) == 3
