"""Hibakeresés, 2026-11-06 (rendszerezett mag-mátrix, 147 eset): a feladatleíró hibás vagy értelmetlen bemeneteire
célzott magyar ValueError – korábban KeyError / ZeroDivisionError / némán elfogadott értelmetlen érték volt."""
import copy
import re

import pytest

from felulet.allapot import betoltheto, tisztit
from felulet.komponensek.kotelezo import hibak
from forgacs_opt.feladatleiro import betolt
from forgacs_opt.peldak import pelda


@pytest.fixture
def c45():
    return tisztit(betoltheto(copy.deepcopy(pelda("c45_katalogus"))))


@pytest.mark.parametrize("modosit, uzenet", [
    (lambda d: d["eltartam"]["pontok"][0].pop("T"), "1. pontnál hiányzik az éltartam"),               # volt: KeyError
    (lambda d: d["eltartam"]["pontok"][0].update(T="abc"), "Nem szám: a(z) 1. pont T-értéke"),
    (lambda d: d["geometria"].update(foido_keplet="0*vc"), "főidő-képlet a döntési változók tartományában nem mindenütt pozitív"),
    (lambda d: d["geometria"].update(foido_keplet="-pi*D*L/(1000*vc*f)"), "nem mindenütt pozitív"),   # volt: negatív költség
    (lambda d: d["gazdasagi"].update(K_M=0.0, K_S=0.0, t_cs=0.0), "gépóradíj (K_M) pozitív"),     # volt: ZeroDivisionError
    (lambda d: d["gazdasagi"].update(K_M=-10.0), "gépóradíj (K_M) pozitív"),
    (lambda d: d["gazdasagi"].update(t_mell=-1.0), "mellékidő (t_mell) nem lehet negatív"),
    (lambda d: d.update(referencia={"vc": 300.0}), "hiányzik: f"),                                     # volt: KeyError
    (lambda d: d.update(referencia={"vc": 0.0, "f": 0.3}), "vc-értéke pozitív"),                        # volt: NaN
    (lambda d: [p.update(suly=0.0) for p in d["eltartam"]["pontok"]], "Minden pont súlya 0"),           # volt: „Singular matrix”
    (lambda d: d["eltartam"]["pontok"][0].update(suly=-1.0), "Negatív súly"),
    (lambda d: d.setdefault("beallitasok", {}).update(ervenyesseg="xyz"), "Ismeretlen érvényességi mód"),
    (lambda d: d.setdefault("beallitasok", {}).update(seed="abc"), "seed) egész szám"),
    (lambda d: d.setdefault("beallitasok", {}).update(ovatos=True, z=-1), "z-szorzója nem lehet negatív"),
    (lambda d: d.setdefault("korlatok", {}).update(T_min=50, T_max=10), "T_min) nagyobb"),
    (lambda d: d["geometria"]["korlat_kepletek"].append({"nev": "x", "keplet": "vc", "min": 400, "max": 300}),
     "legkisebb értéke nagyobb a legnagyobbnál"),
])
def test_celzott_uzenet(c45, modosit, uzenet):
    modosit(c45)
    with pytest.raises(ValueError, match=re.escape(uzenet)):
        betolt(c45)


def test_keplet_doboz_forditott(c45):
    c45["eltartam"] = {"mod": "keplet", "keplet": "T = 2.92e10 * vc**(-3.9255) * f**(-1.5463)", "doboz": {"vc": [450, 150]}}
    with pytest.raises(ValueError, match="érvényességi tartomány \\(vc\\) érvénytelen"):
        betolt(c45)


@pytest.mark.parametrize("keplet, uzenet", [("T = vc*f", "100%-án NŐ az éltartam"),
                                            ("T = -vc*f", "nem ad pozitív, véges éltartamot"),
                                            ("T = 1e6*f**-1.5*vc**-2*(1+0.9*sin(vc/20))", "NŐ az éltartam")])
def test_keplet_hihetoseg_figyelmeztet(c45, keplet, uzenet):
    """A „Saját képlet” út hihetőség-ellenőrzése (S5) korábban nem futott le a valódi útvonalon."""
    c45["eltartam"] = {"mod": "keplet", "keplet": keplet, "doboz": {}}
    *_, uz = betolt(c45)
    assert any(uzenet in u for u in uz)


def test_rendes_keplet_nem_figyelmeztet(c45):
    c45["eltartam"] = {"mod": "keplet", "keplet": "T = 2.92e10 * vc**(-3.9255) * f**(-1.5463)", "doboz": {}}
    *_, uz = betolt(c45)
    assert not uz


def test_felulet_koltseg_lepes_jelzi():
    fd = betoltheto(copy.deepcopy(pelda("c45_katalogus")))
    fd["gazdasagi"].update(K_M=0.0, t_cs=-1.0)
    fd["referencia"] = {"vc": 0.0, "f": 0.3}
    h = " ".join(hibak(fd, "koltseg"))
    assert "gépóradíj (K_M) pozitív" in h and "szerszámcsere-idő (t_cs) nem lehet negatív" in h and "pozitívak" in h
