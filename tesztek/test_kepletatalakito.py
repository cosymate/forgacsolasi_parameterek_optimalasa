"""E.7 – képlet-átalakító: LaTeX, Word lineáris és program-alak ugyanazt adja; hozzárendelés, hibák."""
import numpy as np
import pytest

from forgacs_opt.kepletatalakito import ALLANDO, atalakit, feldolgoz, felismer, latexre, szimbolumok
from forgacs_opt.kepletertelmezo import Keplet, KepletHiba

SZAMOK = {"C_v": 422.03, "m": 0.2876, "y_v": 0.5987}
PROGRAM = "T = (422.03 / (vc * f**0.5987))**(1/0.2876)"


@pytest.mark.parametrize("szoveg, formatum", [
    (r"T=\frac{C_v^{1/m}}{v_c^{1/m} f^{y_v/m}}", "latex"),
    ("T=C_v^(1/m)/(v_c^(1/m) f^(y_v/m))", "program"),
    ("T=C_v^(1/m)/(v_c^(1/m)⋅f^(y_v/m))", "unicodemath"),
])
def test_latex_word_es_program_egyezik(szoveg, formatum):
    assert felismer(szoveg) == formatum
    r = feldolgoz(szoveg, ("vc", "f", "ap"), szamok=SZAMOK)
    assert r["hiba"] is None and not r["hianyzo"] and r["nevek"] == {"v_c": "vc", "f": "f"}
    x = {"vc": np.array([200.0, 285.5]), "f": np.array([0.3, 0.4])}
    assert Keplet(r["vegleges"], ("vc", "f"))(**x) == pytest.approx(Keplet(PROGRAM, ("vc", "f"))(**x), rel=1e-12)


def test_ismeretlen_szimbolum_es_hibak():
    r = feldolgoz(r"T=\frac{C_v^{1/m}}{v_c^{1/m}}", ("vc", "f"))
    assert set(r["hianyzo"]) == {"C_v", "m"} and r["vegleges"] is None
    r = feldolgoz("T = 2 * vc", ("vc",), nevek={"vc": ALLANDO}, szamok={})
    assert r["hianyzo"] == ["vc"]                                    # változó helyett állandónak jelölve, érték nélkül
    with pytest.raises(KepletHiba):
        atalakit(r"T = \int x")
    assert feldolgoz("T = __import__('os')", ("vc",))["hiba"]       # a biztonságos értelmező itt is véd


def test_implicit_szorzas_fuggveny_es_elonezet():
    assert atalakit(r"T = \exp\left(a - b\ln v_c\right)")[0] == "T = exp(a-b*ln(v_c))"
    assert atalakit("T = 2 ln vc")[0] == "T = 2*ln(vc)"
    assert atalakit("t = 1,5 vc f")[0] == "t = 1,5*vc*f"
    assert szimbolumok("T = C_v * vc**m") == ["C_v", "vc", "m"]
    assert latexre("T = 1.2e9*vc**-4.5") == r"T = 1{,}2 \cdot 10^{9} \cdot {\mathit{vc}}^{-4{,}5}"
