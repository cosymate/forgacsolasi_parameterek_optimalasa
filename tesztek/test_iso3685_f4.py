"""G1 – arany teszt valódi szabványos adatsorral: ISO 3685:1993, F melléklet, F.4 táblázat (12 futás, f 0,25 / ap 2,5,
KT = 0,14 mm). A szabvány eredménye: 1/k = −0,2372 → m = 0,237, C = 298,9 m/min, s² = 0,00496 (log10), F = 153,9.
Pontos újraszámolás (CLAUDE.md, 2026-10-25): m = 0,23710, C = 298,76, s²(log10) = 0,00490. Továbbá a klasszikus
ellenőrzési pont: aktív korlát nélkül a költségoptimum éltartama a gazdaságos éltartam T_E = (1/m − 1)(t_cs + K_S/K_M)."""
import copy
import warnings

import numpy as np
import pytest

from forgacs_opt.feladatleiro import betolt
from forgacs_opt.optimum import optimalizal, pont
from forgacs_opt.peldak import pelda

warnings.simplefilter("ignore")

F4 = [(180, 10), (160, 18.5), (140, 24), (140, 20), (125, 36), (160, 13), (125, 44), (180, 8), (160, 15.5), (125, 40),
      (140, 25), (180, 6.5)]
GAZD = {"K_M": 132.69, "K_S": 990.0, "t_cs": 2.0, "t_mell": 2.0}


def iso_feladat(ervenyesseg="doboz"):
    return {"verzio": 1, "muveletelem": "hosszesztergalas", "geometria": {"D": 60.0, "L": 150.0, "ap": 2.5},
            "gep": {"n_max": 4000}, "szerszam": {}, "korlatok": {}, "gazdasagi": dict(GAZD),
            "eltartam": {"mod": "pontok", "modell": "auto",
                         "pontok": [{"vc": float(v), "f": 0.25, "ap": 2.5, "T": float(T), "forras": "meres",
                                     "eredeti": f"ISO 3685 F.4, {i}. futás"} for i, (v, T) in enumerate(F4, 1)]},
            "referencia": {"vc": 160.0, "f": 0.25},
            "beallitasok": {"seed": 1, "megoldo": "auto", "ervenyesseg": ervenyesseg, "ovatos": False}}


def _opt(d, cel):
    fel, me, _, _, uz = betolt(d)
    p = optimalizal(fel, cel, "auto")
    return fel, me, uz, p["eredmenyek"][p["ajanlott"]]


def T_E(m, g=GAZD):
    return (1.0 / m - 1.0) * (g["t_cs"] + g["K_S"] / g["K_M"])


def test_iso_f4_regresszio():
    """Az illesztés a szabvány F.4 eredményét adja: m, C, s²(log10), F; az előtolás és a fogásmélység rögzül."""
    fel, me, uz, _ = _opt(iso_feladat(), "K_m")
    assert me.valasztott == "loglin" and set(me.allando) == {"f", "ap"}
    mod = me.modell
    m = -1.0 / mod.b["vc"]
    C = np.exp(mod.b0 * m)                                                      # ln T = b0 + b1 ln vc → C = e^(b0·m)
    assert m == pytest.approx(0.2371, abs=5e-4) and C == pytest.approx(298.8, abs=0.5)
    s2_log10 = (mod.s / np.log(10.0)) ** 2
    assert s2_log10 == pytest.approx(0.0049, abs=1e-4)
    assert mod.F == pytest.approx(154.0, abs=2.0)
    # egy változónál a GP 5 paraméteres (≥ 10 pont kell) → jelölt, de az egy-SE szabály szerint a log-lineáris marad
    # (a claude.ai-feljegyzés „12 < 14 pont” állítása két változóra vonatkozna)


def test_iso_f4_koltsegoptimum_a_gazdasagos_eltartamon():
    """Költségoptimum: vc ≈ 132,9 m/min, T = T_E (±0,5 %), K_m ≈ 148,0; a jelenlegi (160 m/min) K_m ≈ 157,5."""
    fel, me, _, k = _opt(iso_feladat(), "K_m")
    m = -1.0 / me.modell.b["vc"]
    assert k["vc"] == pytest.approx(132.9, abs=0.5)
    assert k["T"] == pytest.approx(T_E(m), rel=5e-3)
    assert k["K_m"] == pytest.approx(148.0, rel=5e-3) and k["f"] == pytest.approx(0.25)
    r = pont(fel, {"vc": 160.0, "f": 0.25})
    assert r["K_m"] == pytest.approx(157.5, rel=5e-3)


def test_iso_f4_idooptimum_a_doboz_szelen():
    """Időoptimum: korlát nélkül T_P = (1/m − 1)·t_cs ≈ 6,4 min, vc ≈ 192 – a mért tartományon (125–180) kívül;
    dobozzal vc = 180 (a doboz köt), „csak jelzés” beállítással vc ≈ 192."""
    _, _, _, t = _opt(iso_feladat("doboz"), "t_m")
    assert t["vc"] == pytest.approx(180.0, rel=1e-3)
    fel, me, _, t2 = _opt(iso_feladat("jelzes"), "t_m")
    m = -1.0 / me.modell.b["vc"]
    assert t2["T"] == pytest.approx((1.0 / m - 1.0) * GAZD["t_cs"], rel=5e-3)
    assert t2["vc"] == pytest.approx(192.1, abs=1.0)


def test_c45_koltsegoptimum_T_E_akkor_is_ha_az_elotolas_korlat_valtozik():
    """A C45-katalógus esetben (m = 0,2547) a költségoptimum éltartama T_E = 27,7 min – geometriai Ra-val (f 0,402) és a
    Seco-féle óvatosabb Ra-becsléssel (f ≈ 0,317) is, mert a teljesítménykorlát itt nem aktív."""
    for ra, f_vart in (("geometriai", 0.402), ("seco", 0.317)):
        d = copy.deepcopy(pelda("c45_katalogus"))
        d["szerszam"]["ra_modell"] = ra
        d["beallitasok"]["ervenyesseg"] = "jelzes"
        fel, me, _, k = _opt(d, "K_m")
        m = -1.0 / me.modell.b["vc"]
        assert "teljesitmeny" not in k["aktiv_korlatok"]
        assert k["T"] == pytest.approx(T_E(m), rel=5e-3) and T_E(m) == pytest.approx(27.7, abs=0.1)
        assert k["f"] == pytest.approx(f_vart, abs=0.005)
