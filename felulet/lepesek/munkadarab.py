"""2. lépés – Korlátok (R-terv R1; átdolgozva 2026-10-28 – átláthatóság): korlátképletek  min ≤ g(x) ≤ max  a döntési
változókkal és a segédmennyiségekkel. Minden sornál látszik, mennyi a képlet értéke a változók tartományának közepén,
és teljesül-e ott a határ. A képletben szereplő, még meg nem adott nevekre (pl. n_max, kc11) a lépés értéket kér; a
Kienzle-pár a gyártói táblázatból választható, mondatos magyarázattal (H3). Gyakori korlátokhoz mintaképlet szúrható
be. Az éltartam-tartomány két opcionális mező."""
from __future__ import annotations

import numpy as np
import streamlit as st

from .. import allapot
from ..allapot import get, seged_beallit, seged_csoportok, seged_ertek, sablon_kod, ures
from ..definiciok import ALLANDO_CIMKE, ANYAGCSOPORT_LEIRAS, ANYAGOK, KIENZLE_ANYAG
from ..komponensek.feladat_urlap import fejsor, keplet_cella, szamcella, szoveg, torol
from ..komponensek.mezok import cimke, fejlec, hianylista, kulcs, lab, szam, szamfmt
from ..vezerles import korlat_hozzaadasa, korlat_peldabol

SAJAT = "saját (kézzel megadva)"
KAPPA_FELIRAT = {"furas": "Fúró: fél csúcsszög κr", "homlokmaras": "Maró: főél-elhelyezési szög κr"}
KAPPA_SUGO = {
    "furas": "A csúcsszög fele: 118°-os fúrónál 59°, 140°-osnál 70° (a fúró katalóguslapjáról).",
    "homlokmaras": "A maró katalóguslapjáról, pl. 90°, 75° vagy 45°.",
}
KAPPA_ESZT = ("Lapka: főél-elhelyezési szög κr", "A forgácsvastagsághoz (h = f·sin κr). A késtartó jelölésének 3. "
                                                 "betűje (ISO 5608), pl. DCLNR: L → 95°, PSSNR: S → 45°.")
ALLANDO_SUGO = {"eta": "A hajtás hatásfoka; ha nem ismert, 0,8 szokásos.",
                "r_eps": "A lapka jelöléséből (pl. CNMG 12 04 08 → 0,8 mm).",
                "Kg": "Ha a kc1.1 a 0°-os homlokszögre vonatkozik (Sandvik), γ = +6°-os lapkánál 0,94; ismeretlen γ-nál 1.",
                "gamma0": "A lapka homlokszöge fokban, a kc1.1 referencia-homlokszögéhez képest (Sandviknál 0°). A "
                          "fajlagos forgácsolóerőt (1 − γ0/100)-zal szorozza (Sandvik Coromant 2017, H 84. o.). "
                          "Ismeretlen homlokszögnél 0 – ekkor nincs korrekció."}


# ---------------------------------------------------------------------- Kienzle-pár (E.0/3, H3)
DURVA = ("Durva becslés bármely acélra – állandó kc ≈ 2400 N/mm² (Seco: Pc ≈ vc·f·ap/25)", 2400.0, 0.0,
         "S6, 103 / 101. o. (Seco Turning 2026.2: Pc = vc·f·ap/25 kW; ebből kc ≈ 2400 N/mm², állandó)", "durva", False)


def _rovid(anyagcsoport: str) -> str:
    return str(anyagcsoport).split("/")[0].strip()


def kienzle_opciok(gy, anyag=None):
    """A gyártói Kienzle-párok: (felirat, kc11, mc, forrás, anyagcsoport-kód, javasolt). A felirat az anyag LEÍRÁSÁVAL
    kezdődik (nem a gyártó nevével); a munkadarab anyagához illő párok elöl, „javasolt” jellel; végül a durva becslés."""
    if gy is None:
        return []
    javasolt = KIENZLE_ANYAG.get(anyag, ())
    ki = []
    for r in gy.kienzle.itertuples():
        try:
            mc = float(str(r.mc).replace(",", "."))
        except ValueError:
            continue                                  # mc nélküli sor nem használható (a pár csak együtt érvényes)
        kod = _rovid(r.anyagcsoport)
        kem = str(r.kemenyseg)
        kem = "" if kem.startswith("nincs") else " · " + (kem + " N/mm²" if kem.startswith("Rm") else kem)
        jav = kod in javasolt
        felirat = f"{'★ ' if jav else ''}{ANYAGCSOPORT_LEIRAS.get(kod, r.referencia)}{kem} — {r.gyarto} {kod}"
        ki.append((felirat, float(r.kc11), mc, gy.forras_leiras(r.forras_id, *str(r.oldal).split(" / ")[:2]), kod, jav))
    ki.sort(key=lambda o: not o[5])                   # stabil: a javasoltak elöl, egyébként a forrás sorrendje
    return ki + [DURVA]


def kienzle_index(opciok, kc11, mc):
    """A választó állása: a megadott pár listaelemmel egyezik → az; különben „saját”; üres → nincs választás."""
    if ures(kc11) and ures(mc):
        return None
    for i, o in enumerate(opciok):
        if not ures(kc11) and not ures(mc) and abs(o[1] - kc11) < 1e-9 and abs(o[2] - mc) < 1e-9:
            return i
    return len(opciok)


def _elotolas_nev(fd):
    nevek = [v.get("nev") for v in get(fd, "geometria.valtozok", []) or []]
    return "fz" if "fz" in nevek else "f"


def jellemzo_forgacsvastagsag(fd):
    """Egy jellemző forgácsvastagság a magyarázathoz: h, a felhasznált előtolás és κr (szöveg). A pontok előtolásának
    mediánja → az előtolás-korlát vagy a változó tartományának mértani közepe → szokásos érték; κr nélkül 90°."""
    kod = sablon_kod(fd)
    elo = _elotolas_nev(fd)
    ff = [p.get(elo) for p in get(fd, "eltartam.pontok", []) or [] if isinstance(p.get(elo), (int, float))]
    tart = next(((k.get("min"), k.get("max")) for k in get(fd, "geometria.korlat_kepletek", []) or []
                 if (k.get("keplet") or "").strip() == elo and not ures(k.get("min")) and not ures(k.get("max"))), None)
    valt = next(((v.get("min"), v.get("max")) for v in get(fd, "geometria.valtozok", []) or []
                 if v.get("nev") == elo and not ures(v.get("min")) and not ures(v.get("max"))), None)
    if ff:
        f, honnan = float(np.median(ff)), "a pontok mediánja"
    elif tart:
        f, honnan = float(np.sqrt(tart[0] * tart[1])), "az előtolás-korlát közepe"
    elif valt:
        f, honnan = float(np.sqrt(valt[0] * valt[1])), "a változó tartományának közepe"
    else:
        f, honnan = (0.10 if elo == "fz" else 0.25), "szokásos érték"
    kr = seged_ertek(fd, "kr")
    s = np.sin(np.radians(kr)) if not ures(kr) else 1.0
    h = f * s / (2.0 if kod == "furas" else 1.0)
    egys = "mm/fog" if elo == "fz" else "mm/ford"
    keplet = {"furas": "h = f/2·sin κr", "homlokmaras": "h ≈ fz·sin κr (legnagyobb)"}.get(kod, "h = f·sin κr")
    return h, f"{keplet}, {elo} = {szamfmt(f, 3)} {egys}: {honnan}" + ("" if not ures(kr) else ", κr nélkül 90°")


def kienzle_magyarazat(fd, opciok, kc11, mc):
    """A választott pár jelentése mondatokban (H3): mit jelent a két szám, mennyi a kc a felhasználó esetében, és mennyi
    ugyanerre az anyagra a másik gyártó párjával. Streamlit nélkül is hívható (teszt)."""
    if ures(kc11) or ures(mc):
        return []
    h, honnan = jellemzo_forgacsvastagsag(fd)
    kc = kc11 * h ** (-mc)
    ki = [f"A forgácsolóerő Fc = kc·h·b, ahol a fajlagos erő kc = kc1.1·h^(−mc): kc1.1 = {szamfmt(kc11, 0)} N/mm² "
          f"1 mm-es forgácsvastagságra vonatkozik, mc = {str(mc).replace('.', ',')} azt adja meg, mennyivel nő vékonyabb forgácsnál."]
    sor = f"A te esetedben h ≈ {szamfmt(h, 3)} mm ({honnan}) → kc ≈ {szamfmt(kc, 0)} N/mm²."
    sajat = next((o for o in opciok if abs(o[1] - kc11) < 1e-9 and abs(o[2] - mc) < 1e-9), None)
    if sajat is not None and sajat[4] != "durva":
        csoport = next((kodok for kodok in KIENZLE_ANYAG.values() if sajat[4] in kodok and len(kodok) > 1), ())
        tars = [o for o in opciok if o[4] in csoport and o[4] != sajat[4]]
        for o in tars[:1]:
            kc2 = o[1] * h ** (-o[2])
            szazalek = f"{(kc2 / kc - 1) * 100:+.0f}".replace("-", "−")
            sor += (f" Ugyanerre az anyagra a {o[0].split('— ')[-1]} párja {szamfmt(kc2, 0)} N/mm²-t ad ({szazalek} %) – "
                    "a gyártói párok csak a gyakorlati forgácsvastagságon vethetők össze.")
    ki.append(sor)
    return ki


def _kienzle(fd, gy):
    bal, jobb = st.columns([1, 2.6])
    with bal:                                      # F7: az anyagból javasol a választó (★) és a 3. lépés katalógus-segédje
        fd["anyag"] = st.selectbox(cimke("Munkadarab anyaga", kotelezo=False), ANYAGOK,
                                   index=ANYAGOK.index(fd["anyag"]) if fd.get("anyag") in ANYAGOK else None,
                                   placeholder="nincs megadva", key=kulcs("anyag"),
                                   help="Ebből javasol a program vágóerő-adatot (★) és gyártói katalógus-anyagcsoportot.")
    opc = kienzle_opciok(gy, fd.get("anyag"))
    nevek = [o[0] for o in opc] + [SAJAT]
    idx = kienzle_index(opc, seged_ertek(fd, "kc11"), seged_ertek(fd, "mc"))
    val = jobb.selectbox(cimke("Vágóerő-adat: a munkadarab anyaga a gyártói táblázatban"), nevek, index=idx,
                       placeholder="válassz anyagot…", key=kulcs("kienzle"),
                       help="A teljesítmény becsléséhez a fajlagos forgácsolóerő kell (Kienzle: kc1.1 és mc, PÁRBAN, "
                            "egy forrásból). A forgácsolóerő Fc = kc·h·b, ahol kc = kc1.1·h^(−mc): a kc1.1 az 1 mm-es "
                            "forgácsvastagságra vonatkozó fajlagos erő, az mc azt adja meg, mennyivel nő vékonyabb "
                            "forgácsnál. ★ = illik a balra megadott anyaghoz. Ha az anyag nincs a listán, a "
                            "„durva becslés” vagy a saját (pl. anyagszabvány szerinti) pár használható.")
    if val == SAJAT:
        c = st.columns(2)
        with c[0]:
            x = st.number_input(cimke("kc1.1 (h = 1 mm-re)", "N/mm²"), value=seged_ertek(fd, "kc11"), format="%g",
                                step=None, key=kulcs("kc11_sajat"), placeholder="kötelező")
            seged_beallit(fd, "kc11", x, "N/mm²")
        with c[1]:
            x = st.number_input(cimke("mc kitevő"), value=seged_ertek(fd, "mc"), format="%g", step=None,
                                key=kulcs("mc_sajat"), placeholder="kötelező")
            seged_beallit(fd, "mc", x, "–")
    elif val is not None:
        o = opc[nevek.index(val)]
        seged_beallit(fd, "kc11", o[1], "N/mm²")
        seged_beallit(fd, "mc", o[2], "–")
    if val is not None:
        # a két szám általános jelentése a súgóbuborékban van; itt csak az, ami a felhasználó esetére vonatkozik
        sorok = kienzle_magyarazat(fd, opc, seged_ertek(fd, "kc11"), seged_ertek(fd, "mc"))[1:]
        if val != SAJAT:
            sorok.append(f"Forrás: {opc[nevek.index(val)][3]}.")
        if sorok:
            st.caption(" ".join(sorok))


# ---------------------------------------------------------------------- korlátképletek (átdolgozva 2026-10-28)
# gyakori korlátok mintaképlete – csak kiindulás: beszúrás után a képlet, a nevek és a határ is a felhasználóé
MINTA_KORLATOK = (
    ("Fordulatszám [1/min]", "1000*vc/(pi*D)", "legfeljebb: a gép legnagyobb fordulatszáma", None),
    ("Érdesség Ra (Seco pontosabb becslésének kis előtolású közelítése) [µm]", "f**2/(32*r_eps)*1000",
     "legfeljebb: az előírt Ra",
     "Seco Tools Turning 2026, 101. o.: a „Refined estimate” Ra ≈ 770·(1 − x/arcsin x)·rε, x = f/(2rε). Kis előtolásra "
     "(arcsin x ≈ x + x³/6) Ra ≈ 32,1·f²/rε; a 32 ennek kerekítése. f = 0,4 mm/ford, rε = 0,8 mm-nél kb. 4 %-kal kisebb "
     "értéket ad a pontos becslésnél."),
    ("Forgácsolási teljesítmény [kW]", "kc11*(1 - gamma0/100)*(f*sin(kr*pi/180))**(-mc)*ap*f*vc/(60000*eta)",
     "legfeljebb: a gép teljesítménye (Kienzle-féle vágóerővel)",
     "kc = kc1.1·h^(−mc)·(1 − γ0/100), h = f·sin κr (Sandvik Coromant 2017, H 84. o.); a γ0 homlokszög alapértéke 0."),
    ("Előtolási sebesség [mm/min]", "fz*z*1000*vc/(pi*D_c)", "legfeljebb: a gép legnagyobb előtolási sebessége (marás)",
     None),
)


def _kozep_szoveg(fd, s, ert):
    """A korlátképlet értéke a változók tartományának közepén, és teljesül-e ott a határ – hogy látsszon, mit számol."""
    from forgacs_opt.kepletertelmezo import Keplet, KepletHiba
    if not s.get("keplet"):
        return ""
    try:
        k = Keplet(s["keplet"], tuple(ert))
        x = float(k(**{n: ert[n] for n in k.hasznalt}))
    except (KepletHiba, ValueError, TypeError, KeyError):
        return ":gray[–]"
    if not np.isfinite(x):
        return ":gray[–]"
    jo = (ures(s.get("min")) or x >= s["min"]) and (ures(s.get("max")) or x <= s["max"])
    jel = "" if ures(s.get("min")) and ures(s.get("max")) else (" :green[✓]" if jo else " :orange[✗ túllépi]")
    return f"{szamfmt(x, 3 if abs(x) < 10 else 1)}{jel}"


def _korlat_lista(fd):
    """A korlátsorok; visszaad: [(sor, helyőrző)] – a „tartomány közepén” értéket a lépés végén írjuk ki, amikor a
    képletekben szereplő adatok (alul) már a mostani értéküket kapták."""
    kk = fd["geometria"].setdefault("korlat_kepletek", [])
    if not kk:
        st.info("Nincs korlát megadva – a program csak a döntési változók tartományán belül keres.")
        return []
    ar = [1.4, 2.5, 0.8, 0.8, 0.95, 0.42]             # az utolsó oszlop (✕) 1366 px-en se legyen levágva
    fejsor(["Megnevezés", ":red[\\*] Képlet", "Legalább", "Legfeljebb", "Értéke középen", ""], ar)
    helyek = []
    for i, s in enumerate(kk):
        c = st.columns(ar)
        with c[0]: szoveg(s, "nev", "Megnevezés", f"ak_nev_{i}", pelda="pl. fordulatszám [1/min]")
        with c[1]: keplet_cella(s, f"ak_kep_{i}")
        with c[2]: szamcella(s, "min", f"ak_min_{i}", kotelezo=False)
        with c[3]: szamcella(s, "max", f"ak_max_{i}", kotelezo=False)
        helyek.append((s, c[4].empty()))
        c[5].button("✕", key=kulcs(f"ak_del_{i}"), on_click=torol, args=("geometria.korlat_kepletek", i))
    return helyek


def _kozep_kiir(fd, helyek):
    ert = allapot.kozep_ertekek(fd)
    for s, hely in helyek:
        hely.markdown(_kozep_szoveg(fd, s, ert) or " ")


def _hozzaadas(fd):
    c = st.columns([1, 3], vertical_alignment="top")
    c[0].button("+ korlát", on_click=korlat_hozzaadasa, args=("sajat",), key="korlat_hozzaad", width="stretch",
                help="Új üres korlátsor: írd be a képletet és legalább az egyik határt.")
    # beszúrás után nyitva marad (a mezők újraépülése egyébként bezárná) – több minta is felvehető egymás után
    with c[1].expander("Gyakori korlátok mintaképlete", expanded=bool(st.session_state.pop("minta_nyitva", False))):
        st.caption("Beszúrás után minden szerkeszthető. A mintákban a változók neve vc, f (fz), ap – ha a te neveid "
                   "mások, írd át a képletet. A képletben szereplő további neveket (pl. D, r_eps) alul kéri a program.")
        for i, (nev, kep, hatar, sugo) in enumerate(MINTA_KORLATOK):
            cc = st.columns([4, 1], vertical_alignment="center")
            cc[0].markdown(f"**{nev}** – `{kep}` :gray[({hatar})]", help=sugo)
            cc[1].button("Beszúrás", key=f"minta_korlat_{i}", on_click=korlat_peldabol, args=(nev, kep), width="stretch",
                         help=sugo)


def _adat_mezo(fd, n, kod):
    if n == "kr":
        felirat, sugo = (KAPPA_FELIRAT.get(kod), KAPPA_SUGO.get(kod)) if kod in KAPPA_FELIRAT else KAPPA_ESZT
        egys = "°"
    else:
        felirat, egys = ALLANDO_CIMKE.get(n, (n, ""))
        sugo = ALLANDO_SUGO.get(n)
    x = st.number_input(cimke(felirat, egys), value=seged_ertek(fd, n), format="%g", step=None,
                        key=kulcs(f"ka_{n}"), placeholder="kötelező", help=sugo)
    if x is not None or allapot.seged_sor(fd, n) is not None:
        seged_beallit(fd, n, x, egys)


def _korlat_allandok(fd, gy):
    """A korlátképletekben szereplő, máshol meg nem adott nevek értéke (kc1.1, mc, κr, η, rε, n_max …); a Kienzle-pár
    a gyártói táblázatból is választható."""
    nevek = list(dict.fromkeys(seged_csoportok(fd)["korlat"] + allapot.korlat_ismeretlen_nevek(fd)))
    if not nevek:
        return
    st.markdown("**A korlátképletekben szereplő adatok** :gray[– a képletek névvel hivatkoznak rájuk]")
    if {"kc11", "mc"} & set(nevek):
        _kienzle(fd, gy)
    kod = sablon_kod(fd)
    egyeb = [n for n in nevek if n not in ("kc11", "mc")]
    cols = st.columns(4)
    for i, n in enumerate(egyeb):
        with cols[i % 4]:
            _adat_mezo(fd, n, kod)


def _eltartam_tartomany(fd):
    """Az éltartam-tartomány (nem képlet: a modell éltartamára vonatkozik) – két opcionális mező, kapcsoló nélkül."""
    st.markdown("**Éltartam-tartomány** :gray[– ha a túl rövid vagy túl hosszú éltartamot ki akarod zárni]")
    c = st.columns(4)
    with c[0]:
        szam(fd, "korlatok.T_min", "Éltartam legalább T_min", "min", False, k="T_min")
    with c[1]:
        szam(fd, "korlatok.T_max", "Éltartam legfeljebb T_max", "min", False, k="T_max")
    fd["felulet"].setdefault("korlatok", {})["eltartam_tartomany"] = (
        not ures(get(fd, "korlatok.T_min")) or not ures(get(fd, "korlatok.T_max")))


def megjelenit(fd, gy):
    hely = fejlec("munkadarab")
    st.caption("Mit nem léphet túl a javasolt beállítás (pl. a gép fordulatszáma, teljesítménye, az előírt érdesség)? "
               "Minden korlát egy képlet alsó és/vagy felső határral: legalább ≤ képlet ≤ legfeljebb; az „Értéke középen” "
               "oszlop a képlet értéke a döntési változók tartományának közepén. Ha nincs korlát, lépj tovább.")
    helyek = _korlat_lista(fd)
    _hozzaadas(fd)
    _korlat_allandok(fd, gy)
    _kozep_kiir(fd, helyek)
    _eltartam_tartomany(fd)
    lab(fd, "munkadarab", hianylista(hely, fd, "munkadarab"))
