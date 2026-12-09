"""Sablonkönyvtár az általános úthoz (R-terv, konzultáció 2026-10-27; G8).

A program a felhasználó saját képleteire és pontjaira épül: a feladat mindig az általános séma (döntési változók · főidő-
képlet · korlátképletek · éltartam). A „műveletek” csak SABLONOK, amelyek ezt kitöltik – minden képlet szerkeszthető.

Alapelv (a súgóban is): t_g = forgácsolási úthossz / előtolási sebesség, v_f = n·f, n = 1000·vc/(π·D).
A képletek a szokásos tankönyvi / gyártói kézikönyvi alakok (a forrás és az oldalszám a dolgozatba írás előtt
ELLENŐRIZENDŐ – D10-1 „ELLENŐRIZENDŐ” sorai); a beépített műveletelem-osztályokkal (muveletelem/) gépi pontossággal
egyeznek (teszt: tesztek/test_sablonok.py).

    FOIDO_SABLONOK[kod]   → döntési változók, segédmennyiségek, főidő-képlet, a fordulatszámhoz használt átmérő
    korlat_sablon(kod, tipus, adatok) → korlátképlet(ek) + a hozzájuk kellő segédmennyiségek
    altalanosra(feladat)  → egy beépített műveletes feladatleíró ugyanaz általános alakban (példák, régi fájlok)
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

KR = "kr*pi/180"                                   # főél-elhelyezési szög radiánban (kr fokban)


def _s(nev, egyseg, cimke, eltartam=False, sugo=""):
    return {"nev": nev, "egyseg": egyseg, "cimke": cimke, "eltartam": eltartam, "sugo": sugo}


FOIDO_SABLONOK: Dict[str, Dict] = {
    "hosszesztergalas": {
        "nev": "Külső hosszesztergálás", "leiras": "Hengeres felület esztergálása egy fogásban.",
        "valtozok": [("vc", "m/min"), ("f", "mm/ford")],
        "seged": [_s("D", "mm", "Kiinduló átmérő", sugo="A fogás előtti átmérő – az ISO 3685 szerint a vc ezen értelmezett."),
                  _s("L", "mm", "Megmunkált hossz"), _s("ap", "mm", "Fogásmélység", True)],
        "foido": "pi*D*L/(1000*vc*f)", "atmero": "D", "elotolas": "f", "tex": r"t_g=\frac{\pi D L}{1000\,v_c f}"},
    "belso_esztergalas": {
        "nev": "Belső hosszesztergálás (furatesztergálás)", "leiras": "Furat esztergálása egy fogásban.",
        "valtozok": [("vc", "m/min"), ("f", "mm/ford")],
        "seged": [_s("D", "mm", "Furatátmérő (megmunkálandó)"), _s("L", "mm", "Megmunkált hossz"),
                  _s("ap", "mm", "Fogásmélység", True)],
        "foido": "pi*D*L/(1000*vc*f)", "atmero": "D", "elotolas": "f", "tex": r"t_g=\frac{\pi D L}{1000\,v_c f}"},
    "furas": {
        "nev": "Fúrás", "leiras": "Furat fúrása tömör anyagba.",
        "valtozok": [("vc", "m/min"), ("f", "mm/ford")],
        "seged": [_s("d", "mm", "Fúróátmérő"), _s("L", "mm", "Furatmélység"),
                  _s("l_r", "mm", "Rá- és túlfutás", sugo="Szokásos érték 0,3·d (csúcskúp + ráfutás).")],
        "foido": "(L + l_r)*pi*d/(1000*vc*f)", "atmero": "d", "elotolas": "f",
        "tex": r"t_g=\frac{(L+l_r)\,\pi d}{1000\,v_c f}"},
    "homlokmaras": {
        "nev": "Homlokmarás", "leiras": "Sík felület marása homlokmaróval.",
        "valtozok": [("vc", "m/min"), ("fz", "mm/fog")],
        "seged": [_s("L", "mm", "Marási hossz"), _s("D_c", "mm", "Maróátmérő"), _s("z", "–", "Élszám"),
                  _s("ae", "mm", "Fogásszélesség", True), _s("ap", "mm", "Fogásmélység", True),
                  _s("l_be", "mm", "Be- és kifutás", sugo="Szokásos érték D_c/2 + 2 mm.")],
        "foido": "(L + l_be)*pi*D_c/(1000*vc*fz*z)", "atmero": "D_c", "elotolas": "fz",
        "tex": r"t_g=\frac{(L+l_{be})\,\pi D_c}{1000\,v_c f_z z}"},
    "sikesztergalas": {
        "nev": "Síkesztergálás (állandó vc)", "leiras": "Homlokfelület esztergálása D-ről d-re, állandó vágósebességgel.",
        "valtozok": [("vc", "m/min"), ("f", "mm/ford")],
        "seged": [_s("D", "mm", "Külső átmérő"), _s("d", "mm", "Belső átmérő",
                                                    sugo="Tömör darabnál ne 0 legyen: ennél kisebb átmérőn a gép "
                                                         "fordulatszám-határa miatt az állandó vc nem tartható."),
                  _s("ap", "mm", "Fogásmélység", True)],
        "foido": "pi*(D**2 - d**2)/(4000*vc*f)", "atmero": "d", "elotolas": "f",
        "tex": r"t_g=\frac{\pi\,(D^2-d^2)}{4000\,v_c f}"},
    "menetvagas": {
        "nev": "Menetvágás (esztergán)", "leiras": "Menet vágása i fogásban; az előtolás a menetemelkedés (rögzített).",
        "valtozok": [("vc", "m/min")],
        "seged": [_s("D", "mm", "Névleges átmérő"), _s("L", "mm", "Menethossz"), _s("P", "mm", "Menetemelkedés"),
                  _s("i", "–", "Fogások száma")],
        "foido": "i*pi*D*L/(1000*vc*P)", "atmero": "D", "elotolas": None,
        "tex": r"t_g=\frac{i\,\pi D L}{1000\,v_c P}"},
}
SABLON_SORREND = tuple(FOIDO_SABLONOK)


def _n_keplet(atmero: str) -> str:
    return f"1000*vc/(pi*{atmero})"


# ---------------------------------------------------------------------- korlátsablonok
KORLAT_TIPUSOK = {
    "fordulatszam": "Gép: fordulatszám (n = 1000·vc/(π·D))",
    "elotolas": "Előtolás-tartomány (gép vagy lapka)",
    "elotolasi_sebesseg": "Gép: előtolási sebesség (v_f = f·n)",
    "teljesitmeny": "Gép: teljesítmény (Kienzle)",
    "nyomatek": "Gép: nyomaték (Kienzle)",
    "ero": "Forgácsolóerő (Kienzle)",
    "erdesseg": "Felületi érdesség Ra",
    "fogasmelyseg": "Lapka: fogásmélység-ablak",
}


def kienzle_kc(kod: str) -> Optional[str]:
    """A fajlagos forgácsolóerő kc = kc11·h^(−mc)·(1 − γ0/100) képlete a sablon forgácsvastagságával (h).
    Homlokszög-szorzó: Sandvik Coromant 2017 (Training handbook), H 84 (és D 35): kc = kc1·hm^(−mc)·(1 − γ0/100), γ0 fokban
    a kc11 referencia-homlokszögéhez képest; alapérték 0 (nincs korrekció). D8/1, 2026-11-27 – a korábbi „Kg” szorzó
    (1 − 0,01·(γ − γ_ref)) helyett; számszerűen azonos, ha gamma0 = γ − γ_ref."""
    if kod in ("hosszesztergalas", "belso_esztergalas", "sikesztergalas"):
        h = f"f*sin({KR})"
    elif kod == "furas":
        h = f"f/2*sin({KR})"
    elif kod == "homlokmaras":                     # közepes forgácsvastagság (az arcsin fokban)
        h = f"sin({KR})*180*ae*fz/(pi*D_c*asin(ae/D_c)*180/pi)"
    else:
        return None
    return f"kc11*(1 - gamma0/100)*({h})**(-mc)"


def _kienzle_seged(adat: Dict) -> List[Dict]:
    return [{"nev": "kc11", "egyseg": "N/mm²", "ertek": adat.get("kc11"), "eltartam": False},
            {"nev": "mc", "egyseg": "–", "ertek": adat.get("mc"), "eltartam": False},
            {"nev": "kr", "egyseg": "°", "ertek": adat.get("kappa_r"), "eltartam": False},
            # homlokszög: kc = kc1·h^(−mc)·(1 − γ₀/100) – Sandvik Coromant 2017 (Training handbook), H 84 és D 35. o.;
            # γ₀ a kc11 referencia-homlokszögéhez képest (γ − γ_ref), alapérték 0 (D8/1, 2026-11-27)
            {"nev": "gamma0", "egyseg": "°", "ertek": (adat.get("gamma") or 0.0) - (adat.get("gamma_ref") or 0.0),
             "eltartam": False}]


def korlat_sablon(kod: str, tipus: str, adat: Dict) -> Tuple[List[Dict], List[Dict]]:
    """(korlátképletek, szükséges segédmennyiségek) egy korláttípushoz. `adat`: a határok és a modell állandói
    (n_max, n_min, f_min, f_max, vf_max, P_max, eta, M_max, F_max, kc11, mc, kappa_r, gamma, gamma_ref, Ra_max, r_eps,
    ra_modell, ap_min, ap_max). Hiányzó adatnál a mező üres (a felület kötelezőként kéri)."""
    s = FOIDO_SABLONOK[kod]
    atm, elo = s["atmero"], s["elotolas"]
    n = _n_keplet(atm)
    kc = kienzle_kc(kod)
    k, seg = [], []
    if tipus == "fordulatszam":
        k.append({"nev": "fordulatszám", "keplet": n, "min": adat.get("n_min"), "max": adat.get("n_max")})
    elif tipus == "elotolas" and elo:
        k.append({"nev": adat.get("nev") or "előtolás", "keplet": elo, "min": adat.get("f_min"), "max": adat.get("f_max")})
    elif tipus == "elotolasi_sebesseg":
        vf = f"fz*z*{n}" if kod == "homlokmaras" else (f"P*{n}" if kod == "menetvagas" else f"f*{n}")
        k.append({"nev": "előtolási sebesség", "keplet": vf, "max": adat.get("vf_max")})
    elif tipus in ("teljesitmeny", "nyomatek", "ero") and kc:
        seg = _kienzle_seged(adat)
        if tipus == "teljesitmeny":
            seg.append({"nev": "eta", "egyseg": "–", "ertek": adat.get("eta"), "eltartam": False})
            pc = {"furas": f"f*vc*d*{kc}/240000",
                  "homlokmaras": f"ap*ae*fz*z*{n}*{kc}/60000000"}.get(kod, f"{kc}*ap*f*vc/60000")
            k.append({"nev": "teljesítmény (motor)", "keplet": f"{pc}/eta", "max": adat.get("P_max")})
        elif tipus == "nyomatek":
            m = {"furas": f"{kc}*f*d**2/8000", "homlokmaras": f"ap*ae*fz*z*{kc}/(2000*pi)"}.get(kod, f"{kc}*ap*f*{atm}/2000")
            k.append({"nev": "nyomaték", "keplet": m, "max": adat.get("M_max")})
        elif kod not in ("furas", "homlokmaras"):
            k.append({"nev": "forgácsolóerő", "keplet": f"{kc}*ap*f", "max": adat.get("F_max")})
    elif tipus == "erdesseg" and elo == "f":
        seg = [{"nev": "r_eps", "egyseg": "mm", "ertek": adat.get("r_eps"), "eltartam": False}]
        # Ra ≈ 1000·f²/(32·rε): a Seco Turning 2026, 101. o. „Refined estimate” (Ra ≈ 770·(1 − x/arcsin x)·RE, x = f/2RE)
        # sorfejtéséből (arcsin x ≈ x + x³/6) Ra ≈ (770/24)·f²/RE ≈ 32,1·f²/RE; a 32 ennek kerekítése (S68 – saját
        # levezetés). f 0,4, rε 0,8 mm-nél kb. 4 %-kal kisebb a pontos becslésnél. „seco”: a „Rough estimate” 50·f²/RE.
        ra = "f**2*50/r_eps" if adat.get("ra_modell") == "seco" else "f**2/(32*r_eps)*1000"
        k.append({"nev": "érdesség Ra" + (" (Seco durva becslés)" if adat.get("ra_modell") == "seco" else
                                          " (Seco pontosabb becslésének kis előtolású közelítése)"),
                  "keplet": ra, "max": adat.get("Ra_max")})
    elif tipus == "fogasmelyseg":
        k.append({"nev": "lapka: fogásmélység", "keplet": "ap", "min": adat.get("ap_min"), "max": adat.get("ap_max")})
    for x in k:                                     # üres határ kimarad (a felület kötelezőként kéri az egyiket)
        for h in ("min", "max"):
            if x.get(h) is None:
                x.pop(h, None)
    return k, seg


def he_keplet() -> Dict:
    """Az egyenértékű forgácsvastagság (Woxén) származtatott segédmennyiségként – ha megvan, a Colding-modell jelölt.
    he = ap·f / ((ap − rε(1 − cos κr))/sin κr + κr·rε + f/2), κr radiánban (Johansson 2019, 36. o.)."""
    return {"nev": "he", "egyseg": "mm", "eltartam": False,
            "keplet": f"ap*f/((ap - r_eps*(1 - cos({KR})))/sin({KR}) + {KR}*r_eps + f/2)"}


# ---------------------------------------------------------------------- feladat-sablon
def feladat_sablon(kod: str, geometria: Optional[Dict] = None, gep: Optional[Dict] = None) -> Dict:
    """Az általános geometria-szótár a főidő-sablon szerint (a segédmennyiségek értéke a megadott geometriából, ha van);
    ha a gép legnagyobb fordulatszáma ismert, a fordulatszám-korlát is."""
    if kod not in FOIDO_SABLONOK:
        raise ValueError(f"Nincs sablon ehhez: {kod!r}")
    s = FOIDO_SABLONOK[kod]
    g, gep = dict(geometria or {}), dict(gep or {})
    if kod == "furas" and g.get("l_r") is None and g.get("d"):
        g["l_r"] = 0.3 * g["d"]
    if kod == "homlokmaras" and g.get("l_be") is None and g.get("D_c"):
        g["l_be"] = g["D_c"] / 2 + 2
    korl = []
    if gep.get("n_max"):
        korl += korlat_sablon(kod, "fordulatszam", {"n_max": float(gep["n_max"])})[0]
    return {"valtozok": [{"nev": n, "egyseg": e, "min": None, "max": None} for n, e in s["valtozok"]],
            "segedmennyisegek": [{"nev": x["nev"], "egyseg": x["egyseg"], "ertek": g.get(x["nev"]),
                                  "eltartam": x["eltartam"], "cimke": x["cimke"], "sugo": x["sugo"]} for x in s["seged"]],
            "foido_keplet": s["foido"], "korlat_kepletek": korl, "sablon": kod}


def _seged_egyesit(lista: List[Dict], uj: List[Dict]):
    """Új segédmennyiségek hozzáadása (azonos név → az érték frissül, ha meg van adva)."""
    for s in uj:
        r = next((x for x in lista if x["nev"] == s["nev"]), None)
        if r is None:
            lista.append(dict(s))
        elif s.get("ertek") is not None:
            r["ertek"] = s["ertek"]


def altalanosra(d: Dict) -> Dict:
    """Beépített műveletes feladatleíró → ugyanaz általános alakban (sablonnal). A döntési változók tartománya a beépített
    műveletelem keresési határa (gép, szerszám), a korlátok képletként – így az optimum gépi pontossággal egyezik."""
    from .feladatleiro import GEP_ALAP, _szukit
    from .folyamat import Gep
    from .muveletelem import Korlatadat, Szerszamadat, muveletelem
    kod = d.get("muveletelem")
    if kod not in ("hosszesztergalas", "furas", "homlokmaras"):
        return copy.deepcopy(d)
    d = copy.deepcopy(d)
    m = muveletelem(kod)
    g = m.geometria(dict(d.get("geometria") or {}))
    gep_d = dict(d.get("gep") or {})
    gep = Gep(**{**GEP_ALAP, **_szukit(Gep, gep_d)})
    sz_d = dict(d.get("szerszam") or {})
    sz = Szerszamadat(**_szukit(Szerszamadat, sz_d))
    korl = Korlatadat(**_szukit(Korlatadat, d.get("korlatok") or {}))
    geom = feladat_sablon(kod, g, None)
    hat = m.keresesi_hatarok(g, sz, gep)
    for v in geom["valtozok"]:
        v["min"], v["max"] = map(float, hat[v["nev"]])
    seged, kk = geom["segedmennyisegek"], []
    adat = {**{k: getattr(gep, k) for k in ("n_max", "n_min", "vf_max", "P_max", "eta", "M_max", "F_max")},
            "kc11": sz.kc11, "mc": sz.mc, "kappa_r": sz.kappa_r, "gamma": sz.gamma, "gamma_ref": sz.gamma_ref,
            "Ra_max": korl.Ra_max, "r_eps": sz.r_eps, "ra_modell": sz.ra_modell, "ap_min": sz.ap_min, "ap_max": sz.ap_max}

    def tesz(tipus, **felul):
        k, s = korlat_sablon(kod, tipus, {**adat, **felul})
        kk.extend(k)
        _seged_egyesit(seged, s)

    if gep_d.get("n_max") is not None:
        tesz("fordulatszam", n_min=None)
    if gep.vf_max is not None:
        tesz("elotolasi_sebesseg")
    if sz.f_min is not None or sz.f_max is not None:
        tesz("elotolas", f_min=sz.f_min, f_max=sz.f_max,
             nev="lapka: előtolás-ablak" if kod == "hosszesztergalas" else "szerszám: előtolás-ablak")
    if kod == "hosszesztergalas" and (sz.ap_min is not None or sz.ap_max is not None):
        tesz("fogasmelyseg")
    if sz.kc11 is not None and sz.mc is not None:
        tesz("teljesitmeny")
        if gep.M_max is not None:
            tesz("nyomatek")
        if gep.F_max is not None and kod == "hosszesztergalas":
            tesz("ero")
    if kod == "hosszesztergalas" and sz.r_eps is not None:
        if korl.Ra_max is not None and sz.ra_modell != "nincs":
            tesz("erdesseg")
        _seged_egyesit(seged, [{"nev": "r_eps", "egyseg": "mm", "ertek": sz.r_eps, "eltartam": False},
                               {"nev": "kr", "egyseg": "°", "ertek": sz.kappa_r, "eltartam": False}])
        seged.append(he_keplet())
    geom["korlat_kepletek"] = kk
    d["muveletelem"] = "egyeni"
    d["geometria"] = geom
    d["korlatok"] = {k: v for k, v in (d.get("korlatok") or {}).items() if k in ("T_min", "T_max")}
    d.pop("gep", None)
    d.pop("szerszam", None)
    return d
