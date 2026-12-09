"""A felület állandó leírásai (Streamlit nélkül): lépések, az éltartam-tartomány kapcsoló, feliratok, példák."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

LEPESEK = (("muvelet", "Feladat leírása"), ("munkadarab", "Korlátok"), ("eltartam", "Éltartam"),
           ("koltseg", "Költségek"), ("eredmeny", "Eredmény"))
LEPES_KODOK = tuple(k for k, _ in LEPESEK)

# a régi, beépített műveletelemes korlátlisták (a régi feladatleírók és a regi/felulet_e számára; az új felületen a
# korlátok képletek – R-terv, 2026-10-28; itt csak az éltartam-tartomány kapcsoló marad használatban)
BEEPITETT = ("hosszesztergalas", "furas", "homlokmaras")

VALTOZO_NEV = {"vc": ("vágósebesség", "m/min"), "f": ("előtolás", "mm/ford"), "fz": ("fogankénti előtolás", "mm/fog"),
               "ap": ("fogásmélység", "mm"), "ae": ("fogásszélesség", "mm")}

# D5 (2026-11-24): a forrás szabad, nem kötelező címke; ez csak a régi kódok magyar felirata (megjelenítéshez)
from forgacs_opt.eltartam.pontok import REGI_FORRAS_FELIRAT as FORRAS_NEV                       # noqa: E402
FORRAS_PELDAK = ("mérés", "üzemi", "katalógus", "kalkulátor", "irodalom")    # csak a súgóban, példaként
EGYSEGEK = ("perc", "darab/él")

# a felület jelölései a dolgozatéhoz igazodnak (CLAUDE.md X8, Y5, 2026-11-17); a belső és a JSON-kulcsok változatlanok
JEL = {"K_m": "K_e", "t_m": "t_e", "K_S": "K_sz"}     # D7: a K_d, t_d jelölés a felületről kikerült

PELDA_LEIRAS = {
    "c45_katalogus": "Valós gyártói adat: Seco C45-ajánlások + Sandvik-korrekció (9 pont).",
    "m03_keplet": "Irodalmi Taylor-összefüggés képletként (Johansson et al. 2018).",
    "m03_pontok": "Johansson et al. (2018): a C45E-eset a 22 mért pontból.",
    "uzemi_minta": "Katalógus- és üzemi pontok (az éltartam darab/élből percre számolva) – kitalált számok.",
    "homlokmaras_minta": "Homlokmarás Taylor-összefüggéssel – kitalált állandók.",
    "furas_minta": "Fúrás Taylor-összefüggéssel – kitalált állandók.",
}

# a munkadarab anyaga (F7) – csak azok, amelyeket a gyártói adatok név szerint említenek (CLAUDE.md D.12)
ANYAGOK = ("C45 / C45E", "S235 (szerkezeti acél)", "16MnCr5 (betétben edzhető)", "42CrMo4 (nemesíthető, ötvözött)",
           "11SMn30 (automataacél)", "C100 (nagy széntartalmú)", "egyéb / nem tudom")
# a katalógus-segéd anyagcsoport-javaslata (vágósebesség-táblák: csak a C45 igazolt)
ANYAG_JAVASLAT = {"C45 / C45E": {"Sandvik": "CMC 01.2", "Seco": "SMG P4"}}
# a Kienzle-pár javaslata: a forrás név szerint említi az anyagot (Sandvik MC P1.2: „C45”; Seco SMG P1–P6: példaanyag)
KIENZLE_ANYAG = {"C45 / C45E": ("MC P1.2", "SMG P4"), "S235 (szerkezeti acél)": ("SMG P2",),
                 "16MnCr5 (betétben edzhető)": ("SMG P3",), "42CrMo4 (nemesíthető, ötvözött)": ("SMG P5",),
                 "11SMn30 (automataacél)": ("SMG P1",), "C100 (nagy széntartalmú)": ("SMG P6",)}
# a gyártói anyagcsoportok magyar leírása (a Kienzle-választó elsődleges felirata, H3)
ANYAGCSOPORT_LEIRAS = {
    "MC P1.1": "Ötvözetlen acél, C 0,1–0,25 %", "MC P1.2": "Ötvözetlen acél, C 0,25–0,55 % (pl. C45)",
    "MC P1.3": "Ötvözetlen acél, C 0,55–0,80 %", "MC P2.1": "Gyengén ötvözött acél, nem edzett",
    "MC P2.5": "Gyengén ötvözött acél, nemesített", "SMG P1": "Automataacél (pl. 11SMn30)",
    "SMG P2": "Szerkezeti acél (pl. S235JRG2)", "SMG P3": "Betétben edzhető acél (pl. 16MnCr5)",
    "SMG P4": "Nemesíthető szénacél (pl. C45E)", "SMG P5": "Nemesíthető ötvözött acél (pl. 42CrMo4)",
    "SMG P6": "Nagy széntartalmú acél (pl. C100S)",
}



# a korlátképletekben szereplő ismert nevek mezőfelirata és egysége (2. lépés) – a hiánylista is ezt a feliratot használja
ALLANDO_CIMKE = {"kc11": ("Vágóerő: kc1.1", "N/mm²"), "mc": ("Vágóerő: mc kitevő", "–"),
                 "eta": ("Gép: hatásfok η", "–"), "r_eps": ("Lapka: csúcssugár rε", "mm"),
                 "Kg": ("Homlokszög-tényező Kγ = 1 − 0,01·(γ − γ_ref)", "–"),        # régi feladatfájlokhoz
                 "gamma0": ("Lapka: homlokszög γ0 (a kc1.1 referenciájához képest)", "°"),
                 "D": ("Átmérő D", "mm"), "D_c": ("Szerszámátmérő D_c", "mm"), "z": ("Fogszám z", "–"),
                 "L": ("Hossz L", "mm"), "ap": ("Fogásmélység ap", "mm"), "kr": ("Főél-elhelyezési szög κr", "°"),
                 "n_max": ("Gép: legnagyobb fordulatszám n_max", "1/min"), "P_max": ("Gép: teljesítmény P_max", "kW")}


@dataclass(frozen=True)
class KMezo:
    ut: str                       # útvonal a feladatban, pl. "gep.P_max"
    cimke: str
    egyseg: str = ""
    kotelezo: bool = True
    sugo: str = ""
    alap: Optional[float] = None  # bekapcsoláskor kitöltött ésszerű érték (nem 0)


@dataclass(frozen=True)
class Korlat:
    kod: str
    nev: str
    mondat: str
    muveletek: Tuple[str, ...]
    mezok: Tuple[KMezo, ...] = ()
    legalabb_egy: bool = False    # a mezők közül legalább egy kell (pl. T_min vagy T_max)
    kienzle: bool = False         # vágóerő-adat (kc1.1, mc) is tartozik hozzá
    ra_modell: bool = False       # érdesség-becslő választó


ESZT, FUR, MAR = ("hosszesztergalas",), ("furas",), ("homlokmaras",)
KORLATOK = (
    Korlat("teljesitmeny", "Teljesítmény", "a javasolt beállítás nem terheli túl a gépet", BEEPITETT,
           (KMezo("gep.P_max", "Gép: teljesítmény P_max", "kW", sugo="A főorsó-motor névleges teljesítménye (gépkönyv)."),
            KMezo("gep.eta", "Gép: hatásfok η", "–", sugo="A hajtás hatásfoka; ha nem ismert, 0,8 szokásos."),
            KMezo("gep.M_max", "Gép: legnagyobb nyomaték M_max", "Nm", kotelezo=False,
                  sugo="Ha megadod, a nyomaték is korlát (fúrásnál, marásnál fontos).")),
           kienzle=True),
    Korlat("fordulatszam_min", "Legkisebb fordulatszám", "a gép legkisebb fordulatszáma alá nem megy", BEEPITETT,
           (KMezo("gep.n_min", "Gép: legkisebb fordulatszám n_min", "1/min", sugo="A gépkönyvből."),)),
    Korlat("elotolas", "Előtolás-tartomány", "a gépen beállítható előtolás", ESZT + FUR,
           (KMezo("gep.f_min", "Gép: legkisebb előtolás", "mm/ford"), KMezo("gep.f_max", "Gép: legnagyobb előtolás", "mm/ford"))),
    Korlat("elotolasi_sebesseg", "Előtolási sebesség", "a gép legnagyobb előtolási sebessége", MAR,
           (KMezo("gep.vf_max", "Gép: legnagyobb előtolási sebesség v_f,max", "mm/min"),)),
    Korlat("erdesseg", "Felületi érdesség", "az előírt érdesség teljesül (becsült Ra)", ESZT,
           (KMezo("korlatok.Ra_max", "Megengedett érdesség Ra", "µm", sugo="A rajz előírása."),
            KMezo("szerszam.r_eps", "Csúcssugár rε", "mm", sugo="A lapka jelöléséből (pl. CNMG 12 04 08 → 0,8 mm).")),
           ra_modell=True),
    Korlat("lapka", "Lapka ajánlott ablaka", "a lapka (forgácstörő) ajánlott előtolása és fogásmélysége", ESZT,
           (KMezo("szerszam.f_min", "Lapka: legkisebb előtolás", "mm/ford", sugo="A lapka katalóguslapjáról."),
            KMezo("szerszam.f_max", "Lapka: legnagyobb előtolás", "mm/ford"),
            KMezo("szerszam.ap_min", "Lapka: legkisebb fogásmélység", "mm", kotelezo=False),
            KMezo("szerszam.ap_max", "Lapka: legnagyobb fogásmélység", "mm", kotelezo=False))),
    Korlat("lapka", "Fúró ajánlott tartománya", "a fúró katalógus szerinti előtolása és vágósebessége", FUR,
           (KMezo("szerszam.f_min", "Fúró: legkisebb előtolás", "mm/ford"), KMezo("szerszam.f_max", "Fúró: legnagyobb előtolás", "mm/ford"),
            KMezo("szerszam.vc_min", "Fúró: legkisebb vágósebesség", "m/min", kotelezo=False),
            KMezo("szerszam.vc_max", "Fúró: legnagyobb vágósebesség", "m/min", kotelezo=False))),
    Korlat("lapka", "Maró ajánlott tartománya", "a maró katalógus szerinti fogankénti előtolása és vágósebessége", MAR,
           (KMezo("szerszam.f_min", "Maró: legkisebb fogankénti előtolás", "mm/fog"),
            KMezo("szerszam.f_max", "Maró: legnagyobb fogankénti előtolás", "mm/fog"),
            KMezo("szerszam.vc_min", "Maró: legkisebb vágósebesség", "m/min", kotelezo=False),
            KMezo("szerszam.vc_max", "Maró: legnagyobb vágósebesség", "m/min", kotelezo=False))),
    Korlat("eltartam_tartomany", "Éltartam-tartomány", "túl rövid vagy túl hosszú éltartam kizárása",
           BEEPITETT + ("egyeni",),
           (KMezo("korlatok.T_min", "Éltartam: legkisebb T_min", "min", kotelezo=False),
            KMezo("korlatok.T_max", "Éltartam: legnagyobb T_max", "min", kotelezo=False)), legalabb_egy=True),
    # [ELAVULT, 2026-10-26, F4] a karcsúság (L/D) nem függ a döntési változóktól → nem optimálási korlát; helyette
    # figyelmeztetés az eredménynél (lásd lepesek/eredmeny.py), ezért a listából kikerült.
)

# a korlátok saját mezői (kikapcsolt korlátnál nem kerülnek a feladatba); az rε és a κr közös (Colding is használja)
KIENZLE_MEZOK = ("szerszam.kc11", "szerszam.mc", "szerszam.gamma", "szerszam.gamma_ref")


def korlatok(kod: Optional[str]) -> Tuple[Korlat, ...]:
    return tuple(k for k in KORLATOK if kod in k.muveletek)


def sajat_mezok(k: Korlat) -> Tuple[str, ...]:
    ki = tuple(m.ut for m in k.mezok if m.ut not in ("szerszam.r_eps",))
    if k.kienzle:
        ki += KIENZLE_MEZOK
    if k.ra_modell:
        ki += ("szerszam.ra_modell",)
    return ki


KORLAT_SZOVEG = {
    "Ra": "az előírt érdesség", "teljesitmeny": "a gép teljesítménye", "nyomatek": "a nyomaték", "ero": "a forgácsolóerő",
    "n_max": "a legnagyobb fordulatszám", "n_min": "a legkisebb fordulatszám", "f_max": "a gép előtolás-tartománya",
    "f_min": "a gép előtolás-tartománya", "vf_max": "a gép előtolási sebessége", "lapka_f_max": "a lapka előtolás-ablaka",
    "lapka_f_min": "a lapka előtolás-ablaka", "lapka_ap_max": "a lapka fogásmélység-ablaka",
    "lapka_ap_min": "a lapka fogásmélység-ablaka", "szerszam_f_max": "a szerszám előtolás-ablaka",
    "szerszam_f_min": "a szerszám előtolás-ablaka", "szerszam_fz_max": "a szerszám előtolás-ablaka",
    "szerszam_fz_min": "a szerszám előtolás-ablaka", "burok": "a mért pontok tartománya", "T_min": "a legkisebb éltartam",
    "T_max": "a legnagyobb éltartam", "karcsusag": "a karcsúság",
}
