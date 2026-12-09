"""RÉGI parancssori felület (B-terv: adatbázis-modellek, külső hosszesztergálás) – a D-terv óta a `--regi`
kapcsolóval érhető el; a fő útvonal a feladatleíró fájl (`python -m forgacs_opt feladat.json`).

    python -m forgacs_opt --regi --lista
    python -m forgacs_opt M03 --D 80 --L 200 --ap 2.5 --Ra 6.3
    python -m forgacs_opt M03 --D0 90 --Dv 76 --L 200 --Ra 6.3 --fokusz t_d
    python -m forgacs_opt M04 --D 60 --L 150 --ap 1 --Ra 3.2 --megoldo racs --abra ablak.png

Egy fogás: --D és --ap; többfogásos (nagyoló + simító): --D0 és --Dv. Mindkét célfüggvényt kiszámolja,
a --fokusz csak a kiemelést és a referencia-összevetést választja ki. Alapból a megoldó-portfólió fut
(--megoldo auto): GA és PSO, log-konvex feladatnál az egzakt megoldó is; a program ajánlja a jobbat.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import pandas as pd

from .adatbazis import Adatbazis
from .folyamat import Feladat, Gep
from .futtatas import CELOK, MODELLTIPUS_NEV, futtat, valaszthato_modellek
from .portfolio import EGYEZES_SZOVEG
from .tobbfogas import TobbfogasosFeladat

CEL_NEV = {"K": "Legkisebb költség", "t_d": "Legkisebb darabidő"}
MEGOLDO_NEV = {"auto": "automatikus (GA + PSO [+ egzakt], ajánlással)", "mind": "mind (GA, PSO, egzakt, rács)",
               "ga": "genetikus algoritmus", "pso": "részecskeraj (PSO)", "egzakt": "egzakt log-konvex",
               "racs": "rácskeresés"}


def _argumentumok(argv):
    p = argparse.ArgumentParser(prog="python -m forgacs_opt", description="Forgácsolási paraméterek optimálása "
                                "(külső hosszesztergálás) – legkisebb költség és legkisebb darabidő.")
    p.add_argument("modell", nargs="?", help="modellazonosító, pl. M03 (lásd --lista)")
    p.add_argument("--lista", action="store_true", help="a választható modellek listája")
    p.add_argument("--adatbazis", default="adat/adatbazis_kitoltve.xlsx")
    f = p.add_argument_group("feladat")
    f.add_argument("--L", type=float, help="megmunkált hossz (mm)")
    f.add_argument("--D", type=float, help="egy fogás: átmérő (mm)")
    f.add_argument("--ap", type=float, help="egy fogás: fogásmélység (mm)")
    f.add_argument("--D0", type=float, help="többfogásos: nyersdarab-átmérő (mm)")
    f.add_argument("--Dv", type=float, help="többfogásos: kész átmérő (mm)")
    f.add_argument("--ap-simito", type=float, default=0.5, help="többfogásos: simító fogásmélység (mm)")
    f.add_argument("--ap-nagyolo-max", type=float, help="többfogásos: legnagyobb nagyoló fogásmélység (mm)")
    f.add_argument("--Ra", type=float, help="megengedett érdesség (µm)")
    f.add_argument("--extrapolal", action="store_true", help="a modell érvényességi tartományán kívül is keres")
    f.add_argument("--burok", choices=("be", "ki"),
                   help="a mérési pontok konvex burka keresési korlát-e (alapból: Coldingnál be, Taylornál ki – "
                        "ilyenkor csak jelzés)")
    f.add_argument("--burok-margo", type=float, default=0.0, help="relatív log-margó a burok körül, pl. 0.1 = 10%%")
    f.add_argument("--T-min", type=float, help="legkisebb megengedett éltartam (min), pl. 15")
    f.add_argument("--T-max", type=float, help="legnagyobb éltartam (min); T_min = T_max: rögzített éltartam")
    f.add_argument("--LD-max", type=float, default=3.0,
                   help="megengedett karcsúság L/D a kész átmérővel (tokmány ~3, csúcs ~10; 0 = nincs korlát)")
    g = p.add_argument_group("gép (alapértékek: a dolgozat fő gépe – a ToolGuide „Közepes” forgatóközpontja; "
                             "a régi 7,5 kW-os példagép: --P 7.5 --n-max 3000 --M-max 0)")
    g.add_argument("--P", type=float, default=25.0, help="főhajtás teljesítménye (kW)")
    g.add_argument("--eta", type=float, default=0.8, help="hatásfok")
    g.add_argument("--n-min", type=float, default=50); g.add_argument("--n-max", type=float, default=4000)
    g.add_argument("--f-min", type=float, default=0.05, help="legkisebb munkaelőtolás (mm/ford)")
    g.add_argument("--f-max", type=float, default=0.6, help="legnagyobb munkaelőtolás (mm/ford; nem a gyorsjárat)")
    g.add_argument("--vf-max", type=float, help="legnagyobb előtolási sebesség v_f = f·n (mm/min), CNC-gépeknél")
    g.add_argument("--F-max", type=float, help="megengedett forgácsolóerő (N)")
    g.add_argument("--M-max", type=float, default=200.0, help="megengedett nyomaték (Nm); 0 = nincs korlát")
    k = p.add_argument_group("gazdasági adatok (alapértékek: az adatbázis Gazdasagi lapja)")
    k.add_argument("--KM", type=float, help="gép + kezelő költsége (Ft/min)")
    k.add_argument("--KS", type=float, help="egy szerszámél költsége (Ft/él)")
    k.add_argument("--tcs", type=float, help="szerszámcsere-idő (min)")
    k.add_argument("--tmell", type=float, help="mellékidő darabonként (min)")
    m = p.add_argument_group("optimálás és kimenet")
    m.add_argument("--fokusz", choices=CELOK, default="K", help="kiemelt célfüggvény")
    m.add_argument("--megoldo", choices=("auto", "mind", "ga", "pso", "egzakt", "racs"), default="auto",
                   help="auto: GA + PSO (+ egzakt, ha a feladat log-konvex), a program ajánlja a jobbat; mind: + rács")
    m.add_argument("--modszer", choices=("ga", "racs"), help="(régi kapcsoló) egyetlen megoldó: ga vagy racs")
    m.add_argument("--seed", type=int, default=1, help="a GA és a PSO véletlenszám-generátorának kezdőértéke")
    m.add_argument("--abra", help="technológiai ablak mentése (egy fogásnál), pl. ablak.png")
    return p, p.parse_args(argv)


def _pont_sor(e):
    s = (f"vc = {e['vc']:.1f} m/min, f = {e['f']:.3f} mm/ford, n = {e['n']:.0f} 1/min, T = {e['T']:.1f} min")
    if "Pc" in e:
        s += f", Pc = {e['Pc']:.2f} kW"
    if "Ra" in e:
        s += f", Ra = {e['Ra']:.2f} µm"
    if "he" in e:
        s += f", he = {e['he']:.3f} mm"
    return s


def _tovabbi_pontok(r, cel):
    """A portfólió nem ajánlott megoldóinak pontjai (a technológiai ablakra, halványan)."""
    from .portfolio import NEV
    pf = r["portfolio"].get(cel)
    if not pf:
        return []
    return [(NEV[m], e) for m, e in pf["eredmenyek"].items() if e is not None and m != pf["ajanlott"]]


def main(argv=None):
    parser, a = _argumentumok(argv)
    db = Adatbazis(a.adatbazis)
    pd.set_option("display.width", 200)
    if a.lista or not a.modell:
        print(valaszthato_modellek(db)[["Anyag", "Lapka", "Eredet", "modelltipus", "Kienzle", "r_eps"]].to_string())
        if not a.lista:
            print("\nAdj meg egy modellt (pl. python -m forgacs_opt M03 --D 80 --L 200 --ap 2.5).")
        return 0

    if a.L is None:
        parser.error("a megmunkált hossz (--L) kötelező")
    gyakorlati = dict(T_min=a.T_min, T_max=a.T_max, LD_max=a.LD_max or None,
                      burok=None if a.burok is None else a.burok == "be", burok_margo=a.burok_margo)
    if a.D0 is not None and a.Dv is not None:
        feladat = TobbfogasosFeladat(D0=a.D0, Dv=a.Dv, L=a.L, Ra_max=a.Ra, ap_simito=a.ap_simito,
                                     ap_nagyolo_max=a.ap_nagyolo_max, tartomanyon_belul=not a.extrapolal, **gyakorlati)
    elif a.D is not None and a.ap is not None:
        feladat = Feladat(D=a.D, L=a.L, ap=a.ap, Ra_max=a.Ra, tartomanyon_belul=not a.extrapolal, **gyakorlati)
    else:
        parser.error("egy fogáshoz --D és --ap, többfogásoshoz --D0 és --Dv kell")

    gep = Gep(P_max=a.P, eta=a.eta, n_min=a.n_min, n_max=a.n_max, f_min=a.f_min, f_max=a.f_max,
              F_max=a.F_max, M_max=a.M_max or None, vf_max=a.vf_max)
    gazd = db.gazdasagi_alap()
    gazd = replace(gazd, **{k: v for k, v in (("K_M", a.KM), ("K_S", a.KS), ("t_cs", a.tcs), ("t_mell", a.tmell))
                            if v is not None})
    megoldo = a.modszer or a.megoldo
    r = futtat(db, a.modell, feladat, gep, gazd, modszer=megoldo, seed=a.seed)

    print(f"{r['szerszam'].nev}   megoldó: {MEGOLDO_NEV[megoldo]}")
    print(f"Gép: P = {gep.P_max:g} kW (η = {gep.eta:g}), n = {gep.n_min:g}–{gep.n_max:g} 1/min"
          + (f", M_max = {gep.M_max:g} Nm" if gep.M_max else ""))
    print(f"Éltartam-modell: {MODELLTIPUS_NEV.get(r['modelltipus'], r['modelltipus'])}")
    print(f"Gazdasági adatok: K_M = {gazd.K_M:.1f} Ft/min, K_S = {gazd.K_S:.0f} Ft/él, "
          f"t_cs = {gazd.t_cs:g} min, t_mell = {gazd.t_mell:g} min")
    for s in r["figyelmeztetesek"]:
        print(f"FIGYELEM: {s}")
    for cel in sorted(CELOK, key=lambda c: c != a.fokusz):     # a fókusz kerül előre
        e = r["eredmenyek"][cel]
        jel = "►" if cel == a.fokusz else " "
        print(f"\n{jel} {CEL_NEV[cel]}" + ("  (fókusz)" if cel == a.fokusz else ""))
        if e is None:
            print("    nincs megengedett megoldás")
            continue
        print(f"    K = {e['K']:.1f} Ft/db, t_d = {e['t_d']:.3f} min/db   ({e['kiertekelesek']} kiértékelés)")
        pf = r["portfolio"][cel]
        if pf and len(pf["osszevetes"]) > 1:
            print(f"    {pf['indoklas']}")
            print(f"    egyezés: {EGYEZES_SZOVEG[pf['egyezes']]}" + ("  (újrafuttatva további seedekkel)"
                                                                      if pf["ujrafuttatva"] else ""))
        if r["tobbfogas"]:
            print(f"    fogásterv: {e['fogasterv'].leiras}")
            for alt in e.get("alternativak", []):
                if not alt["valasztott"]:
                    ertek = f"{alt[cel]:.3f}" if alt[cel] is not None else "nincs megengedett megoldás"
                    print(f"    (vizsgált másik terv: {alt['fogasterv']} – {cel} = {ertek})")
            for p in e["fogasok"]:
                print(f"    {p['tipus']:<8} D = {p['D']:.1f} mm, ap = {p['ap']:.3f} mm: {_pont_sor(p)}")
                print(f"             aktív korlátok: {p['aktiv_korlatok']}"
                      + (f", tartomány határán: {p['tartomany_hataran']}" if p["tartomany_hataran"] else ""))
        else:
            print(f"    {_pont_sor(e)}")
            print(f"    aktív korlátok: {e['aktiv_korlatok']}"
                  + (f", tartomány határán: {e['tartomany_hataran']}" if e["tartomany_hataran"] else ""))
            if cel == a.fokusz:
                for ref in r["referenciak"][cel]:
                    if "megtakaritas_%" in ref:
                        print(f"    vs {ref['nev']:<17} vc = {ref['vc']:6.1f}, f = {ref['f']:.3f}: megtakarítás "
                              f"{round(ref['megtakaritas_%'], 1) + 0.0:5.1f}%" + ("  [korrigált referencia]" if ref["korrigalt"] else "")
                              + ("  [burkon kívül – extrapolált]" if ref.get("burkon_belul") is False else ""))

    if a.abra:
        if r["tobbfogas"]:
            print("\nA technológiai ablak csak egy fogásra készül (--D, --ap).")
        else:
            from .abrak import technologiai_ablak
            technologiai_ablak(feladat, r["szerszam"], gep, gazd, cel=a.fokusz,
                               optimumok={"költség-optimum": r["eredmenyek"]["K"],
                                          "idő-optimum": r["eredmenyek"]["t_d"]},
                               referenciak=[x for x in r["referenciak"][a.fokusz] if x["nev"] != "klasszikus (T_E)"
                                            and x["nev"] != "klasszikus (T_P)"],
                               cim=f"{r['szerszam'].nev} – technológiai ablak", fajl=a.abra,
                               tovabbi_pontok=_tovabbi_pontok(r, a.fokusz))
            print(f"\nTechnológiai ablak mentve: {a.abra} (+ PDF)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
