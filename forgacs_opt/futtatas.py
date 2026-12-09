"""A felületek (parancssor, grafikus felület) közös számítási rétege.

Mindkét célfüggvényre (legkisebb költség, legkisebb darabidő) optimál. Összegyűjti a modellre vonatkozó
figyelmeztetéseket is (hiányzó erő- vagy Ra-modell, feltételezett értékek), hogy a felület ne hallgassa el őket.
"""
from __future__ import annotations

import warnings
from typing import Optional, Union

from .adatbazis import Adatbazis
from .folyamat import Feladat, Gazdasagi, Gep
from .tobbfogas import TobbfogasosFeladat
from . import portfolio, referencia

CELOK = ("K", "t_d")

# az éltartam-modell variánsai (a feladatkiírás 2. pontja: „lefedhető szerszáméltartam-variánsok”)
MODELLTIPUS_NEV = {
    "taylor_kiterjesztett": "kiterjesztett Taylor – T^m = Cv / (vc·f^yv·ap^xv)",
    "taylor_egyszeru": "egyszerű Taylor – T^m = C / vc (f és ap rögzített, csak vc-re optimál)",
    "colding": "Colding – he-alapú, 5 állandó (érvényesség a vc–he síkon)",
}

# adatteljesség: (jel, rövid név, magyarázat)
TELJESSEG = {
    "zold":  ("🟢", "teljes", "Taylor + erőmodell + illesztett érdességmodell – minden korlát ellenőrizhető."),
    "sarga": ("🟡", "részleges", "Taylor + erőmodell; az érdesség csak geometriai becslés (Ra ≈ f²/(32·rε))."),
    "piros": ("🔴", "hiányos", "Nincs erőmodell: a teljesítmény-, erő- és nyomatékkorlát nem ellenőrizhető"),
}


def valaszthato_modellek(db: Adatbazis):
    """Az optimálható modellek összefoglaló táblája (teljes kiterjesztett Taylor, egyszerű Taylor rögzített
    f_ref/ap_ref-fel, Colding), az adatteljesség besorolásával (zold / sarga / piros)."""
    o = db.osszefoglalo()
    o = o[o["teljes_Taylor"] | o["modelltipus"].isin(["taylor_egyszeru", "colding"])].copy()
    o["teljesseg"] = [adatteljesseg(s) for _, s in o.iterrows()]
    return o


def adatteljesseg(sor) -> str:
    """Zöld: Taylor + erőmodell + illesztett Ra; sárga: Taylor + erőmodell, Ra csak geometriai becslés;
    piros: nincs erőmodell (és jellemzően érdességmodell sem)."""
    if not sor["Kienzle"]:
        return "piros"
    return "zold" if sor["Ra_illesztett"] else "sarga"


def teljesseg_leiras(sor) -> str:
    jel, nev, szoveg = TELJESSEG[adatteljesseg(sor)]
    if adatteljesseg(sor) == "piros":
        szoveg += "; érdességmodell sincs." if not sor["r_eps"] else "; az érdesség csak geometriai becslés."
    if sor["Eredet"] == "irodalmi":
        szoveg += " Irodalmi (nem saját mérésből illesztett) állandók."
    return f"{jel} {nev.capitalize()} adatkészlet: {szoveg}"


def futtat(db: Adatbazis, modell_id: str, feladat: Union[Feladat, TobbfogasosFeladat], gep: Gep,
           gazd: Optional[Gazdasagi] = None, modszer: str = "ga", seed: Optional[int] = 1) -> dict:
    """Optimálás mindkét célfüggvényre. modszer: a megoldó – 'ga' (könyvtári alap), 'pso', 'egzakt', 'racs', vagy
    portfólió: 'auto' (GA + PSO [+ egzakt], ajánlással – a CLI és a felület alapja), 'mind' (+ rács); lásd
    forgacs_opt.portfolio. Visszaad: szerszam, eredmenyek {'K': ..., 't_d': ...} (az AJÁNLOTT megoldó eredménye),
    portfolio {'K': ..., 't_d': ...} (minden megoldó eredménye, ajánlás, egyezés-jelzés), referenciak (ha az optimum
    egyetlen fogás), figyelmeztetesek, tobbfogas (bool)."""
    gazd = gazd or db.gazdasagi_alap()
    figy = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        szerszam = db.szerszam(modell_id)
    figy += [str(x.message) for x in w]
    if szerszam.ero is None:
        figy.append("A modellhez nincs erőmodell: a teljesítmény-, erő- és nyomatékkorlát nem ellenőrizhető.")
    if feladat.Ra_max is not None and szerszam.ra is None:
        figy.append("A modellhez nincs érdességmodell (r_ε sem ismert): az Ra-korlát nem ellenőrizhető.")
    elif feladat.Ra_max is not None and type(szerszam.ra).__name__ == "GeometriaiRa":
        figy.append("Ra: geometriai becslés (Ra ≈ f²/(32·rε)), valószínűleg alulbecsült – a valós érték jellemzően "
                    "nagyobb, ezért az érdességkorlátos optimum optimista (túl nagy f).")

    tobbfogas = isinstance(feladat, TobbfogasosFeladat)
    elt = szerszam.eltartam
    if getattr(elt, "tipus", "") == "taylor_egyszeru":
        fr, ar = f"{elt.f_ref:g}".replace(".", ","), f"{elt.ap_ref:g}".replace(".", ",")
        figy.append(f"Egyszerű Taylor-modell (T^m = C/vc): csak f = {fr} mm/ford és ap = {ar} mm mellett érvényes – "
                    "az optimálás csak a vágósebességre fut, az előtolás és a fogásmélység rögzített.")
    D_kesz = feladat.Dv if tobbfogas else feladat.D - 2.0 * feladat.ap
    if feladat.LD_max is not None and feladat.L / D_kesz > feladat.LD_max:
        ld, ld_max = f"{feladat.L / D_kesz:.2f}".replace(".", ","), f"{feladat.LD_max:g}".replace(".", ",")
        figy.append(f"Karcsú munkadarab: L/D = {ld} > {ld_max} (megengedett) – csúcsos befogással (szegnyereg) "
                    "nagyobb L/D engedhető meg, vagy rövidebb L szükséges.")
    eredmenyek, refs, portfoliok = {}, {}, {}
    for cel in CELOK:
        try:
            p = portfolio.megold(feladat, szerszam, gep, gazd, cel=cel, megoldo=modszer, seed=seed)
        except ValueError as hiba:              # pl. a fogásterv nem állítható elő (hiányzó ap-határ)
            p = None
            uzenet = f"A fogásterv nem állítható elő: {hiba}" if tobbfogas else f"Az optimálás nem futtatható: {hiba}"
            if uzenet not in figy:
                figy.append(uzenet)
        portfoliok[cel] = p
        e = p["eredmenyek"][p["ajanlott"]] if p is not None and p["ajanlott"] is not None else None
        if p is not None:
            for m, ok in p["nem_alkalmazhato"].items():
                s = f"{portfolio.NEV[m]}: {ok}."
                if modszer not in ("auto", "mind") and s not in figy:
                    figy.append(s)
            if p["egyezes"] == "nem egyezik":
                figy.append(f"{'Költség' if cel == 'K' else 'Darabidő'}-optimum: {portfolio.EGYEZES_SZOVEG['nem egyezik']} "
                            f"(legnagyobb eltérés {p['max_elteres_pct']:.3f}%).".replace(".", ",", 1))
        if tobbfogas:
            if e is not None:
                figy += [s for s in e["figyelmeztetesek"] if s not in figy]
            # referenciák: csak ha az optimum egyetlen fogás (a referenciamódszerek egy fogásra értelmezettek)
            egy = (Feladat(D=feladat.D0, L=feladat.L, ap=e["fogasterv"].ap_simito, Ra_max=feladat.Ra_max,
                           tartomanyon_belul=feladat.tartomanyon_belul, T_min=feladat.T_min, T_max=feladat.T_max,
                           LD_max=feladat.LD_max, burok=feladat.burok, burok_margo=feladat.burok_margo)
                   if e is not None and e["fogasterv"].n_nagyolo == 0 else None)
        else:
            egy = feladat
        if egy is not None:
            vc_k, f_k = db.katalogus_referencia(modell_id)
            r = [x for x in (referencia.katalogus(vc_k, f_k, egy, szerszam, gep, gazd),
                             referencia.tartomany_kozep(egy, szerszam, gep, gazd),
                             referencia.klasszikus(egy, szerszam, gep, gazd, cel=cel)) if x]
            refs[cel] = referencia.osszehasonlit(e, r, cel) if e is not None else r
        else:
            refs[cel] = []
        eredmenyek[cel] = e
    if all(e is None for e in eredmenyek.values()):
        figy.append("Nincs megengedett megoldás: a gép, a lapka és a modell érvényességi tartománya együtt "
                    "nem enged meg egyetlen pontot sem (pl. a fogásmélység a tartományon kívül esik).")
    return {"szerszam": szerszam, "eredmenyek": eredmenyek, "referenciak": refs,
            "modelltipus": getattr(szerszam.eltartam, "tipus", ""), "portfolio": portfoliok, "megoldo": modszer,
            "figyelmeztetesek": figy, "tobbfogas": tobbfogas, "gazd": gazd, "seed": seed}
