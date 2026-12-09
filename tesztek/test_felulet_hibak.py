"""Hibakeresés (2026-10-26, a felhasználó kérése): a felület ismert hibaokainál célzott, javítható üzenet jelenik meg,
nyers traceback / kivétel soha; a ponttábla tizedesvesszőt és -pontot is elfogad (H1, F10–F12); F13 (azonos éltartamú
pontok); hibás képlet; megengedett megoldás nélküli feladat diagnózisa."""
import copy
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from felulet.allapot import betoltheto, tabla_ertelmez
from forgacs_opt.peldak import pelda

APP = str(Path(__file__).resolve().parents[1] / "felulet" / "app.py")
VALT = ("vc", "f", "ap")


def _tabla(sorok):
    return pd.DataFrame([{**dict(zip((*VALT, "eltartam", "egyseg", "forras"), s))} for s in sorok])


def test_tizedesvesszo_es_pont_is_jo():
    """H1/F10: „0,2” és „0.2” egyaránt 0,2; szóköz ezres tagolásként is elfogadott."""
    r = tabla_ertelmez(_tabla([("435", "0,2", "2,5", "15", "perc", "katalógus"),
                               ("1 000", "0.3", "2.5", "12,5", "perc", "mérés")]), VALT)
    assert not r["hibak"] and [p["f"] for p in r["pontok"]] == [0.2, 0.3]
    assert r["pontok"][1]["vc"] == 1000.0 and r["pontok"][1]["T"] == 12.5


def test_plauzibilitas_es_hibas_cella():
    """F10: f = 2 mm/ford gyanús (elmaradt tizedesvessző?) – a sor bent marad, sárga figyelmeztetéssel; „abc” hiba – a
    sor kimarad, soronkénti üzenettel."""
    r = tabla_ertelmez(_tabla([("300", "2", "2,5", "15", "perc", "mérés"), ("300", "abc", "2,5", "15", "perc", "mérés")]),
                       VALT)
    assert len(r["pontok"]) == 1 and "1. sor: f = 2" in r["gyanus"][0] and "tizedesvessző" in r["gyanus"][0]
    assert r["hibak"][0].startswith("2. sor: nem értelmezhető szám") and "„abc”" in r["hibak"][0]


def test_uj_sor_alapertekei():
    """F11: az új sor hiányzó ap-je a 2. lépésből, az egység perc – soha nem „None”. D5 (2026-11-24): a forráscímke nem
    kötelező, hiányzó → üres; a súly 1."""
    r = tabla_ertelmez(_tabla([("300", "0,25", None, "15", None, None)]), VALT, {"ap": 2.5})
    p = r["pontok"][0]
    assert p["ap"] == 2.5 and p["T"] == 15.0 and p["forras"] == "" and p["suly"] == 1.0 and r["kitoltve"]


def test_hianyos_sor_uzenete():
    r = tabla_ertelmez(_tabla([("300", None, None, "15", "perc", "mérés")]), VALT)
    assert not r["pontok"] and r["hibak"] == ["1. sor hiányos – hiányzik: f, ap."]


def _at(fd, lepes):
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    at.session_state["feladat"] = fd
    at.session_state["lepes"] = lepes
    at.session_state["v"] = 99
    at.run()
    assert not at.exception, at.exception
    return at


def _alap(**eltartam):
    d = copy.deepcopy(pelda("c45_katalogus"))
    d["eltartam"] = {"modell": "auto", **eltartam}
    return betoltheto(d)


def test_azonos_eltartamu_pontok_celzott_uzenet_f13():
    """F13: 3 pont, mind T = 15 min → nincs kivétel; célzott üzenet a teendővel; a „Tovább” tiltott."""
    pontok = [{"vc": v, "f": f, "ap": 2.5, "T": 15.0, "forras": "katalogus"} for v, f in ((435, 0.2), (375, 0.3), (330, 0.4))]
    at = _at(_alap(mod="pontok", pontok=pontok), "eltartam")
    hibak = " ".join(e.value for e in at.error)
    assert "ugyanarra az éltartamra (15 perc)" in hibak and "éltartam-kiterjesztést" in hibak
    assert at.button(key="tovabb_eltartam").disabled


def test_hibas_keplet_magyar_uzenettel():
    """Lezáratlan zárójel → „egy nyitó zárójel nincs lezárva”, kivétel nélkül; a „Tovább” tiltott."""
    fd = _alap(mod="keplet", keplet_eredeti="T = 1.2e9 * (vc^-4,5 * f^-2,7", doboz={})
    at = _at(fd, "eltartam")
    szoveg = " ".join(e.value for e in at.error) + " ".join(m.value for m in at.markdown)
    assert "nincs lezárva" in szoveg
    assert at.button(key="tovabb_eltartam").disabled


def test_nincs_megoldas_diagnozis():
    """Teljesíthetetlen érdesség (Ra 0,05 µm) → nincs megengedett megoldás; az üzenet megnevezi a korlátot és a
    javítás lépését (ugrógomb), nyers hiba nélkül."""
    d = copy.deepcopy(pelda("c45_katalogus"))
    d["korlatok"]["Ra_max"] = 0.05
    at = _at(betoltheto(d), "eredmeny")
    at.button(key="optimalizalas").click().run()
    assert not at.exception, at.exception
    hibak = " ".join(e.value for e in at.error)
    assert "érdesség Ra" in hibak and "2. lépés" in hibak
    assert any(b.label.startswith("Ugrás a javításhoz: 2.") for b in at.button)


def test_kevesebb_pont_mint_parameter_nem_omlik_ossze():
    """Két pont, két változó (vc és f is változik) → a modell nem azonosítható: célzott üzenet, nincs kivétel."""
    pontok = [{"vc": 435.0, "f": 0.2, "ap": 2.5, "T": 15.0}, {"vc": 330.0, "f": 0.4, "ap": 2.5, "T": 25.0}]
    at = _at(_alap(mod="pontok", pontok=pontok), "eltartam")
    assert any("legalább" in e.value for e in at.error) and at.button(key="tovabb_eltartam").disabled
