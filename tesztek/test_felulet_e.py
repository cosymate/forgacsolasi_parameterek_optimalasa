"""E-terv – az új felület (felulet/app.py) böngésző nélkül (Streamlit AppTest) és a Streamlit-független részei:
kötelezőség-logika, betöltés/tisztítás, ponttábla, Kienzle-választó, látható elemszám-korlát (E.9)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from felulet.allapot import betoltheto, ponttabla, tablabol, tisztit
from felulet.komponensek.kotelezo import hianyzo
from felulet.lepesek.munkadarab import kienzle_index, kienzle_magyarazat, kienzle_opciok
from forgacs_opt.eltartam.gyartoi import Gyartoi
from forgacs_opt.feladatleiro import betolt
from forgacs_opt.optimum import optimalizal
from forgacs_opt.peldak import PELDAK, pelda

APP = str(Path(__file__).resolve().parents[1] / "felulet" / "app.py")


def _app():
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    return at


def _md(at):
    return " ".join(m.value for m in at.markdown)


def _katt(at, kulcs):
    at.button(key=kulcs).click().run()
    assert not at.exception, at.exception


def _szammezo(at, cimke_resz):
    return next(n for n in at.number_input if cimke_resz in n.label)


def _mezo(lista, elotag):
    """A kulcs eleje szerinti beviteli elem (a kulcs végén a feladat verziója áll: „av_nev_0__3”)."""
    return next(x for x in lista if (x.key or "").startswith(elotag + "__"))


def _sajat_feladat(at):
    """1. lépés kitöltése saját képletekkel (2026-10-28: nincs sablon): vc, f; D, L; LaTeX-főidő."""
    _katt(at, "uj_feladat")
    _mezo(at.text_input, "av_nev_0").set_value("vc"); _mezo(at.text_input, "av_egy_0").set_value("m/min")
    _mezo(at.number_input, "av_min_0").set_value(100.0); _mezo(at.number_input, "av_max_0").set_value(400.0)
    at.run()
    next(b for b in at.button if b.label == "+ változó").click().run()
    _mezo(at.text_input, "av_nev_1").set_value("f"); _mezo(at.text_input, "av_egy_1").set_value("mm/ford")
    _mezo(at.number_input, "av_min_1").set_value(0.1); _mezo(at.number_input, "av_max_1").set_value(0.5)
    at.run()
    for _ in range(2):
        next(b for b in at.button if b.label == "+ segédmennyiség").click().run()
    nev = [t for t in at.text_input if (t.key or "").startswith("as_nev_")]
    nev[0].set_value("D"); nev[1].set_value("L"); at.run()
    ert = [n for n in at.number_input if (n.key or "").startswith("as_ert_")]
    ert[0].set_value(60.0); ert[1].set_value(150.0); at.run()
    at.text_area[0].set_value(r"t_g=\frac{\pi D L}{1000 v_c f}").run()
    assert not at.exception, at.exception


def test_d6_fo_valtozo_valaszto():
    """D6: „vc” mellett a választó a „vc”-n áll, és a feladatba nem kerül kijelölés; „vc” nélkül üresen indul
    (tartalék: az első változó), és a tudatos választás – az első változóé is – bekerül a feladatba."""
    at = _app()
    _sajat_feladat(at)
    sb = _mezo(at.selectbox, "fo_valtozo")
    assert sb.value == "vc" and "fo_valtozo" not in at.session_state["feladat"]["eltartam"]
    _mezo(at.text_input, "av_nev_0").set_value("v"); at.run()
    sb = _mezo(at.selectbox, "fo_valtozo")
    assert sb.value is None and "fo_valtozo" not in at.session_state["feladat"]["eltartam"]
    sb.set_value("v").run()
    assert not at.exception, at.exception
    assert at.session_state["feladat"]["eltartam"]["fo_valtozo"] == "v"


def test_kotelezo_mezok_es_tovabb_gomb():
    """(1) Üres feladat (sablon nélkül): a „Tovább” tiltott, a hiánylista helyes, nincs 0 alapérték; E.9: elemszám-
    korlát; a 2. lépésben a korlát mintaképlete a képletben szereplő adatot (r_eps) és a határt kéri, és kiírja a képlet
    értékét a tartomány közepén."""
    at = _app()
    _katt(at, "uj_feladat")
    assert at.button(key="tovabb_muvelet").disabled
    assert "1. változó neve" in _md(at) and "Főidő-képlet" in _md(at)
    assert "Sablon" not in " ".join(s.label for s in at.selectbox)       # a sablonválasztó kikerült (2026-10-28)
    assert len(at.number_input) <= 2 and len(at.toggle) == 0            # E.9 felső korlát (tudatosan módosítandó)
    assert all(n.value is None for n in at.number_input)                # nincs 0 alapérték
    _sajat_feladat(at)
    assert not at.button(key="tovabb_muvelet").disabled
    assert any("Próbaszámítás: t_g" in c.value for c in at.caption)
    _katt(at, "tovabb_muvelet")
    assert not at.button(key="tovabb_munkadarab").disabled               # korlát nélkül is továbbléphet
    assert not at.toggle                                                  # az éltartam-tartomány kapcsoló nélkül
    _katt(at, "korlat_hozzaad")                                           # üres sor: nem tesz kötelezővé semmit
    assert not at.button(key="tovabb_munkadarab").disabled
    _katt(at, "minta_korlat_1")                                           # felületi érdesség – mintaképlet
    assert at.button(key="tovabb_munkadarab").disabled                   # a korlát határa és az r_eps kötelező
    assert "Lapka: csúcssugár rε (r_eps)" in _md(at) and "határa" in _md(at)   # a hiánylista a mező feliratát használja
    _mezo(at.number_input, "ka_r_eps").set_value(0.8)
    _mezo(at.number_input, "ak_max_1").set_value(6.3)
    at.run()
    assert not at.button(key="tovabb_munkadarab").disabled
    assert "1,953 :green[✓]" in _md(at)                                   # f = √(0,1·0,5): 0,05/(32·0,8)·1000


def test_c45_pelda_eredmenye_valtozatlan():
    """(2) A C45-példa betöltése → 5. lépés: 44,09 Ft/db (a számítási mag változatlan)."""
    at = _app()
    at.selectbox(key="pelda_valaszto").set_value("c45_katalogus").run()
    _katt(at, "pelda_betoltes")
    _katt(at, "optimalizalas")
    assert not at.error, [e.value for e in at.error]
    assert "44,09 Ft" in [m.value for m in at.metric] and "Költség / műveletelem K_e" in [m.label for m in at.metric]
    ft = " ".join(str(getattr(m, "value", "")) for m in at.metric) + " ".join(c.value for c in at.caption)
    assert "/db" not in ft and "K_d" not in ft                       # D7: a műveletelemre vonatkozó érték „Ft”, „min”
    assert "Miért ez az eredmény?" in _md(at)


def test_eltartam_valtozok_nelkul():
    """2026-10-28 (felhasználói jelzés): elnevezett döntési változó nélkül a 3. lépés nem mutat csonka ponttáblát
    (csak Éltartam + Forrás oszloppal), hanem az 1. lépésre küld."""
    at = _app()
    _katt(at, "uj_feladat")
    _katt(at, "nav_eltartam")
    assert any("döntési változókat" in w.value for w in at.warning)
    assert not any(b.key == "mod_pontok" for b in at.button)
    assert "Döntési változók (1. lépés)" in _md(at) and at.button(key="tovabb_eltartam").disabled
    _katt(at, "eltartam_ugras_1")
    assert at.session_state["lepes"] == "muvelet"


def test_kepletszerkeszto_a_feluleten():
    """(3) A LaTeX-képlet ismeretlen szimbólumai pirosan jelennek meg és a hiánylistába kerülnek."""
    at = _app()
    _sajat_feladat(at)
    _katt(at, "nav_eltartam")
    _katt(at, "mod_keplet")
    at.text_area[0].set_value(r"T=\frac{C_v^{1/m}}{v_c^{1/m} f^{y_v/m}}").run()
    assert not at.exception, at.exception
    assert "Hozzárendelés hiányzik" in _md(at) and "„C_v”" in _md(at)
    assert at.latex, "nincs szedett előnézet"


def test_kienzle_valaszto_gyartoi_part_mutat():
    """(4) A Seco P4 értékeinél (2000; 0,15) a választó a Seco SMG P4 sort mutatja, nem „saját”-ot; H3: a felirat az
    anyag leírásával kezdődik, a munkadarab anyagához illő pár elöl, és a magyarázat a felhasználó esetére számol."""
    gy = Gyartoi()
    opc = kienzle_opciok(gy)
    i = kienzle_index(opc, 2000.0, 0.15)
    assert opc[i][0].startswith("Nemesíthető szénacél (pl. C45E)") and opc[i][0].endswith("Seco SMG P4")
    assert kienzle_index(opc, 1234.0, 0.2) == len(opc) and kienzle_index(opc, None, None) is None
    c45 = kienzle_opciok(gy, "C45 / C45E")
    assert {o[4] for o in c45[:2]} == {"MC P1.2", "SMG P4"} and c45[0][0].startswith("★")
    assert c45[-1][4] == "durva" and c45[-1][1:3] == (2400.0, 0.0)
    fd = {"muveletelem": "hosszesztergalas", "szerszam": {"kappa_r": 90.0}, "eltartam": {"pontok": [{"f": 0.2}]}}
    szoveg = " ".join(kienzle_magyarazat(fd, opc, 2000.0, 0.15))
    assert "h ≈ 0,200 mm" in szoveg and "kc ≈ 2 546 N/mm²" in szoveg       # 2000·0,2^−0,15 = 2546,2
    assert "Sandvik MC P1.2 párja 2 393 N/mm²" in szoveg and "(−6 %)" in szoveg   # 1600·0,2^−0,25 = 2392,6
    at = _app()
    at.selectbox(key="pelda_valaszto").set_value("c45_katalogus").run()
    _katt(at, "pelda_betoltes")
    _katt(at, "nav_munkadarab")
    sb = next(s for s in at.selectbox if "Vágóerő-adat" in s.label)
    assert sb.value.endswith("Seco SMG P4")
    assert any("kc ≈" in c.value and "Forrás: S6" in c.value for c in at.caption)


def test_kappa_nincs_elotoltve_es_ures_segedsor_nem_kotelezo():
    """F1: a főél-elhelyezési szög nincs előtöltve (95° fúrónál hibás volna); F2: az üres segédmennyiség-, képletes- és
    korlátsor nem válik kötelezővé és nem okoz „None”-hibát; F4: a karcsúság nincs a korlátok között."""
    at = _app()
    _sajat_feladat(at)
    _katt(at, "nav_munkadarab")
    _katt(at, "minta_korlat_2")                                           # teljesítmény (Kienzle) – mintaképlet
    kappa = _szammezo(at, "κr")
    assert kappa.value is None and "[°]" in kappa.label
    assert any("Vágóerő-adat" in s.label for s in at.selectbox)
    assert not any(t.label.startswith("Karcsúság") for t in at.toggle)
    _katt(at, "uj_feladat")
    for b in ("+ segédmennyiség", "+ képletes mennyiség"):
        next(x for x in at.button if x.label == b).click().run()
    _katt(at, "nav_munkadarab")
    _katt(at, "korlat_hozzaad")
    assert not at.exception and "None" not in _md(at)
    h = [c for l in ("muvelet", "munkadarab") for c, _ in hianyzo(at.session_state["feladat"], l)]
    assert not any("segédmennyiség" in c or "korlát" in c for c in h), h


def test_anyagcsoport_elteres_figyelmeztet():
    """(5) C45-höz más anyagcsoport választása sárga figyelmeztetést ad."""
    at = _app()
    at.selectbox(key="pelda_valaszto").set_value("c45_katalogus").run()
    _katt(at, "pelda_betoltes")
    _katt(at, "nav_eltartam")
    s = lambda c: next(x for x in at.selectbox if x.label == c)
    s("Munkadarab anyaga").set_value("C45 / C45E").run()
    s("Gyártó").set_value("Sandvik").run()
    assert s("Anyagcsoport").value == "MC P1.2 / CMC 01.2"                # javaslat
    s("Anyagcsoport").set_value("CMC 02.1").run()
    assert any("nem a(z) C45 / C45E csoportja" in w.value for w in at.warning)


def test_ponttabla_nincs_none_es_oda_vissza():
    """(6) A megjelenített ponttáblában nincs „None”; az éltartam mindig perc (2026-10-28: nincs „Egység” oszlop) – a
    régi darab/él pontok betöltéskor percre számolódnak (T = N · t_g)."""
    fd = betoltheto(pelda("uzemi_minta"))
    p = fd["eltartam"]["pontok"]
    assert all(x.get("N") is None and x["T"] > 0 for x in p)
    assert [x["T"] for x in p][-2:] == pytest.approx([10.5, 21.0], rel=0.01)    # 30 és 52 db/él (CLAUDE.md, D.10/3)
    assert "db/él" in p[-1]["eredeti"]
    df = ponttabla(p, ("vc", "f", "ap"))
    assert "egyseg" not in df.columns
    lathato = df[["vc", "f", "ap", "eltartam", "forras"]]
    assert not lathato.isna().any().any() and "None" not in lathato.astype(str).values
    assert "üzemi" in set(df["forras"])
    vissza = tablabol(df, ("vc", "f", "ap"))
    assert [x["T"] for x in vissza] == pytest.approx([x["T"] for x in p], rel=1e-5)


@pytest.mark.parametrize("nev", list(PELDAK))
def test_peldak_betoltese_es_tisztitasa(nev):
    """A példák a felület állapotán át (betoltheto → tisztit) ugyanazt a feladatot adják."""
    fd = betoltheto(pelda(nev))
    assert not hianyzo(fd, "eredmeny"), hianyzo(fd, "eredmeny")
    a, _, _, _, _ = betolt(pelda(nev))
    b, _, _, _, _ = betolt(tisztit(fd))
    ka = optimalizal(a, "K_m", "pso")["eredmenyek"]["pso"]
    kb = optimalizal(b, "K_m", "pso")["eredmenyek"]["pso"]
    assert kb["K_m"] == pytest.approx(ka["K_m"], rel=1e-9)


def test_altalanos_muvelet_a_feluleten():
    """R1/E.5: üres feladat – saját változók, segédmennyiségek, LaTeX-főidő, saját (Taylor-alakú) éltartam-képlet,
    költségek (a mellékidő és a jelenlegi beállítás kapcsoló nélküli, opcionális mező) → optimum."""
    at = _app()
    _sajat_feladat(at)
    assert any("Próbaszámítás: t_g" in c.value for c in at.caption)
    _katt(at, "tovabb_muvelet")
    _katt(at, "tovabb_munkadarab")
    assert not any(b.key == "mod_csalad" for b in at.button)              # a család mód kikerült (2026-10-28)
    _katt(at, "mod_keplet")
    at.text_area[0].set_value("T = (230/(vc*f^0,4))^(1/0,25)").run()
    for n, v in zip(at.number_input, (150.0, 400.0, 0.15, 0.45)):
        n.set_value(v)
    at.run()
    _katt(at, "tovabb_eltartam")
    assert not at.toggle
    for n, v in zip(at.number_input, (132.69, 990.0, 2.0)):
        n.set_value(v)
    at.run()
    assert not at.button(key="tovabb_koltseg").disabled
    _mezo(at.number_input, "ref_vc").set_value(300.0); at.run()           # részben kitöltött jelenlegi beállítás
    assert at.button(key="tovabb_koltseg").disabled and "minden változót adj meg" in _md(at)
    _mezo(at.number_input, "ref_f").set_value(0.3); at.run()
    _katt(at, "tovabb_koltseg")
    _katt(at, "optimalizalas")
    assert not at.error and len(at.metric) == 4, [e.value for e in at.error]
    fel, _, _, _, _ = betolt(tisztit(at.session_state["feladat"]))
    assert fel.eltartam.log_konvex                                        # hatványszorzat képlet → egzakt megoldó is
