"""D4/D5/D8 – általános optimálás, kimenet, feladatleíró, parancssor; a D.10 validációs esetei."""
import copy
import json
import warnings

import numpy as np
import pytest

from forgacs_opt.feladatleiro import betolt
from forgacs_opt.kimenet import eredmeny, json_ba
from forgacs_opt.optimum import optimalizal, pont
from forgacs_opt.peldak import pelda

warnings.simplefilter("ignore")


def _opt(d, cel, megoldo="auto"):
    fel, me, ref, _, _ = betolt(d)
    p = optimalizal(fel, cel, megoldo)
    return fel, me, p, p["eredmenyek"][p["ajanlott"]]


def test_c45_katalogus_d12_7():
    """D.12/7: K-opt vc ≈ 285,5, f ≈ 0,40, T ≈ 27,7, K_m ≈ 44,1 (K ≈ 309,5); t-opt vc ≈ 392, T ≈ 8,0 (15 kW köt);
    referencia (375; 0,3): T ≈ 14,8, K_m ≈ 54,7 (K ≈ 320,0). Tűrés: vc ±2%, f ±0,005, K_m ±1%."""
    d = pelda("c45_katalogus")
    fel, me, p, k = _opt(d, "K_m")
    assert p["ajanlott"] == "egzakt" and p["egyezes"] == "egyezik"
    assert k["vc"] == pytest.approx(285.5, rel=0.02) and k["f"] == pytest.approx(0.40, abs=0.005)
    assert k["T"] == pytest.approx(27.7, rel=0.02) and k["K_m"] == pytest.approx(44.1, rel=0.01)
    assert k["K"] == pytest.approx(309.5, rel=0.01)
    _, _, _, t = _opt(d, "t_m")
    assert t["vc"] == pytest.approx(392, rel=0.02) and t["T"] == pytest.approx(8.0, rel=0.03)
    assert "teljesitmeny" in t["aktiv_korlatok"]
    r = pont(fel, {"vc": 375.0, "f": 0.3})
    assert r["T"] == pytest.approx(14.8, rel=0.01) and r["K_m"] == pytest.approx(54.7, rel=0.01)
    assert r["K"] == pytest.approx(320.0, rel=0.01)
    # doboz nélkül (csak jelzés) ugyanígy; alapbeállítással (burok-korlát) a (330; 0,40) mérési pontra kerül
    d2 = copy.deepcopy(d); d2["beallitasok"]["ervenyesseg"] = "jelzes"
    _, _, _, k2 = _opt(d2, "K_m")
    assert k2["vc"] == pytest.approx(285.5, rel=0.02) and k2["f"] == pytest.approx(0.402, abs=0.005)
    d3 = copy.deepcopy(d); d3["beallitasok"]["ervenyesseg"] = "burok"
    _, _, _, k3 = _opt(d3, "K_m")
    assert k3["vc"] == pytest.approx(330.0, rel=1e-3) and "burok" in k3["aktiv_korlatok"]


def test_uzemi_minta_d10_3():
    """D.10/3 (kitalált számok): m ≈ 0,211, y_v ≈ 0,596; K-opt vc ≈ 164,5, f ≈ 0,402, T ≈ 35,5, K ≈ 337,3;
    referencia (260; 0,25): K ≈ 358,4; t-opt vc ≈ 228, T ≈ 7,5."""
    d = pelda("uzemi_minta")
    fel, me, p, k = _opt(d, "K_m")
    m, C, y = fel.eltartam.taylor_alak()
    assert m == pytest.approx(0.211, abs=1e-3) and y["f"] == pytest.approx(0.596, abs=1e-3)
    uzem = me.tabla[me.tabla["forras"] == "uzem"]
    assert sorted(uzem["T"].round(1)) == [10.5, 21.0]                       # 30 és 52 db/él → T = N·t_g
    assert k["vc"] == pytest.approx(164.5, rel=0.01) and k["f"] == pytest.approx(0.402, abs=0.002)
    assert k["T"] == pytest.approx(35.5, rel=0.01) and k["K"] == pytest.approx(337.3, rel=0.002)
    assert pont(fel, {"vc": 260.0, "f": 0.25})["K"] == pytest.approx(358.4, rel=0.002)
    _, _, _, t = _opt(d, "t_m")
    assert t["vc"] == pytest.approx(228, rel=0.01) and t["T"] == pytest.approx(7.5, rel=0.02)


def test_m03_keplet_vs_pontok_d10_1():
    """D.10/1: a kiterjesztett Taylor képletként és a 22 pontból (log-lineáris) → K_m ≤ 1%, vc ≤ 3%."""
    _, _, _, k1 = _opt(pelda("m03_keplet"), "K_m")
    d = pelda("m03_pontok"); d["eltartam"]["modell"] = "loglin"
    fel, me, _, k2 = _opt(d, "K_m")
    assert k1["K"] == pytest.approx(362.19, rel=1e-4) and k1["vc"] == pytest.approx(240.8, rel=1e-3)
    assert k2["K_m"] == pytest.approx(k1["K_m"], rel=0.01) and k2["vc"] == pytest.approx(k1["vc"], rel=0.03)
    # automatikus választásnál a Colding nyer (LOO), és az optimum a régi M20-hoz közeli
    d = pelda("m03_pontok")
    fel, me, _, k3 = _opt(d, "K_m")
    assert me.valasztott == "colding" and k3["K"] == pytest.approx(353.9, rel=0.01)


def test_muveletelemek_egzakt_vs_metaheurisztika():
    """D.10/4: homlokmarás és fúrás – hatványfüggvényes esetben a GA/PSO az egzakttal egyezik."""
    for nev in ("homlokmaras_minta", "furas_minta"):
        for cel in ("K_m", "t_m"):
            _, _, p, k = _opt(pelda(nev), cel)
            assert p["ajanlott"] == "egzakt" and p["egyezes"] == "egyezik", nev
            for m in ("ga", "pso"):
                assert p["eredmenyek"][m][cel] == pytest.approx(k[cel], rel=1e-4)


def test_ovatos_optimum_es_rogzites():
    d = pelda("uzemi_minta")
    d["beallitasok"]["ovatos"] = True
    fel, me, p, k = _opt(d, "K_m")
    assert "egzakt" in p["nem_alkalmazhato"] and k["T_ovatos"] < k["T"]
    _, _, _, k0 = _opt(pelda("uzemi_minta"), "K_m")
    assert k["vc"] < k0["vc"]                                             # óvatosabb → kisebb vágósebesség
    # csak vc-ben változó pontok: f rögzítődik a pontok értékén
    d = pelda("uzemi_minta")
    d["eltartam"]["pontok"] = [p for p in d["eltartam"]["pontok"] if p["forras"] == "katalogus"]
    fel, me, p, k = _opt(d, "K_m")
    assert fel.rogzitett == {"f": pytest.approx(0.25)} and k["f"] == pytest.approx(0.25)


def test_kimenet_referencia_erzekenyseg_json(tmp_path):
    fel, me, ref, megoldo, _ = betolt(pelda("c45_katalogus"))
    e = eredmeny(fel, megoldo, ref)
    assert e["referencia"]["valtozas_pct"]["K_m"] == pytest.approx(100 * (44.09 / 54.67 - 1), abs=0.5)
    erz = {(s["tenyezo"][:4], s["szorzo"]): s for s in e["gazdasagi_erzekenyseg"]}
    assert len(erz) == 6 and all(s["veszteseg_pct"] >= -1e-6 for s in erz.values())
    s = json_ba(e, tmp_path / "e.json")
    vissza = json.loads(s)
    assert vissza["optimumok"]["K_m"]["vc"] == pytest.approx(e["optimumok"]["K_m"]["vc"])


def test_parancssor_uj(tmp_path, capsys):
    from forgacs_opt.__main__ import main
    from forgacs_opt.peldak import ment_mind
    ment_mind(tmp_path)
    assert main([str(tmp_path / "c45_katalogus.json"), "--json", str(tmp_path / "ki.json"),
                 "--abra", str(tmp_path / "abrak")]) == 0
    ki = capsys.readouterr().out
    assert "Legkisebb költség" in ki and "K_e = 44,09" in ki
    assert (tmp_path / "ki.json").exists() and (tmp_path / "abrak" / "ablak.png").exists()
    assert (tmp_path / "abrak" / "eltartam.png").exists() and (tmp_path / "abrak" / "loo.png").exists()


def test_javasolt_kovetkezo_proba():
    """D9: pontokból épített modellnél 1–3 javaslat a költségoptimum +10%-os környezetében, egymástól távol;
    képletes (bizonytalanság nélküli) modellnél nincs javaslat."""
    from forgacs_opt.kovetkezo_proba import javasol
    fel, _, _, _, _ = betolt(pelda("c45_katalogus"))
    k = optimalizal(fel, "K_m")["eredmenyek"]["egzakt"]
    j = javasol(fel, k)
    assert 1 <= len(j) <= 3 and all(p["K_m_tobblet_pct"] <= 10.0 + 1e-9 for p in j)
    L = np.log([[p["vc"], p["f"]] for p in j])
    assert all(np.linalg.norm(L[a] - L[b]) >= 0.1 for a in range(len(j)) for b in range(a))
    fel2, _, _, _, _ = betolt(pelda("m03_keplet"))
    assert javasol(fel2, optimalizal(fel2, "K_m")["eredmenyek"]["egzakt"]) == []


def test_munkadarab_osszegzes_d7():
    """D7: a darabköltség a műveletelemenkénti költségoptimumok összege + K_M·t_mell (független műveletelemeknél)."""
    from forgacs_opt.munkadarab import betolt_munkadarab
    from forgacs_opt.peldak import munkadarab_minta
    r = betolt_munkadarab(munkadarab_minta())
    assert len(r["muveletelemek"]) == 3 and not r["figyelmeztetesek"]
    egyenkent = []
    for d in munkadarab_minta()["muveletelemek"]:
        fel, _, _, _, _ = betolt(d)
        egyenkent.append(optimalizal(fel, "K_m")["eredmenyek"]["egzakt"]["K_m"])
    assert r["K_darab"] == pytest.approx(sum(egyenkent) + 132.69 * 3.0, rel=1e-6)
    assert r["t_darab"] <= r["t_darab_koltsegoptimumban"] + 1e-12


def test_keplet_mod_es_hibas_keplet():
    d = pelda("m03_keplet")
    d["eltartam"] = {"mod": "keplet", "keplet": "T = (422.03 / (vc * f**0.5987 * ap**0.2185))**(1/0.2876)",
                     "doboz": d["eltartam"]["doboz"]}
    _, _, p, k = _opt(d, "K_m")
    # 2026-10-28: a hatványszorzat alakú képletet a program felismeri → az egzakt megoldó is fut, és egyezik
    assert k["K"] == pytest.approx(362.19, rel=1e-4) and "egzakt" not in p["nem_alkalmazhato"]
    d["eltartam"]["keplet"] = "T = __import__('os')"
    from forgacs_opt.kepletertelmezo import KepletHiba
    with pytest.raises(KepletHiba):
        betolt(d)
