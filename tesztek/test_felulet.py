"""A közös számítási réteg és a parancssori felület."""
import warnings
from pathlib import Path

import pytest

from forgacs_opt import Adatbazis, Feladat, TobbfogasosFeladat
from forgacs_opt.regi_cli import main   # a régi (B-terv) parancssor; a D-terv óta: python -m forgacs_opt --regi …
from forgacs_opt.futtatas import futtat, valaszthato_modellek
from test_genetikus import GEP

DB = str(Path(__file__).parents[1] / "adat" / "adatbazis_kitoltve.xlsx")


@pytest.fixture(scope="module")
def db():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Adatbazis(DB)


def test_valaszthato_modellek_es_adatteljesseg(db):
    m = valaszthato_modellek(db)
    # M06/M07: egyszerű Taylor (A2) – optimálható csak vc-re; M02: csak Ra-modell → nem választható
    assert {"M01", "M03", "M04", "M06"} <= set(m.index) and "M02" not in m.index
    assert m.loc["M04", "teljesseg"] == "zold"                                    # Taylor + Kienzle + illesztett Ra
    assert m.loc["M03", "teljesseg"] == m.loc["M01", "teljesseg"] == "sarga"     # Ra csak geometriai becslés
    assert m.loc["M09", "teljesseg"] == "piros"                                   # nincs erőmodell


def test_futtat_mindket_celra_es_figyelmeztet(db):
    r = futtat(db, "M03", Feladat(D=80, L=200, ap=2.5, Ra_max=6.3), GEP, modszer="racs")
    assert set(r["eredmenyek"]) == {"K", "t_d"} and all(r["eredmenyek"].values())
    assert any("geometriai becslés" in s for s in r["figyelmeztetesek"])        # M03-nak nincs illesztett Ra-modellje
    r = futtat(db, "M09", Feladat(D=100, L=200, ap=3, Ra_max=3.2), GEP, modszer="racs")
    assert any("nincs erőmodell" in s for s in r["figyelmeztetesek"])
    assert any("nincs érdességmodell" in s for s in r["figyelmeztetesek"])


def test_futtat_tobbfogas_es_nincs_megoldas(db):
    r = futtat(db, "M03", TobbfogasosFeladat(D0=90, Dv=76, L=200, Ra_max=6.3), GEP, modszer="racs")
    assert r["tobbfogas"] and any("simító fogásmélység" in s for s in r["figyelmeztetesek"])
    r = futtat(db, "M04", Feladat(D=60, L=150, ap=3.0, Ra_max=3.2), GEP, modszer="racs")
    assert any("Nincs megengedett megoldás" in s for s in r["figyelmeztetesek"])


def test_parancssor(capsys, tmp_path):
    assert main(["M04", "--adatbazis", DB, "--D", "60", "--L", "150", "--ap", "1", "--Ra", "3.2",
                 "--fokusz", "t_d", "--abra", str(tmp_path / "ablak.png")]) == 0
    ki = capsys.readouterr().out
    assert "► Legkisebb darabidő" in ki and "Legkisebb költség" in ki and "aktív korlátok" in ki
    assert (tmp_path / "ablak.png").exists() and (tmp_path / "ablak.pdf").exists()
