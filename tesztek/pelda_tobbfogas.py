"""Bemutató: többfogásos külső hosszesztergálás (nagyoló + simító) optimálása mindkét célfüggvényre.

    python pelda_tobbfogas.py              # mindhárom eset, genetikus algoritmussal
    python pelda_tobbfogas.py --racs M03   # egy eset, szakaszonkénti rácskereséssel
"""
import sys
import warnings
from forgacs_opt import Adatbazis, GABeallitas, TobbfogasosFeladat, optimalizal_tobbfogas
from pelda import ADATBAZIS, GEP

TOBBFOGAS_ESETEK = {   # modell: feladat (D0 → Dv, simító ap = 0,5 mm, ha a modell tartománya engedi)
    "M04": TobbfogasosFeladat(D0=60.0, Dv=54.0, L=150.0, Ra_max=3.2),
    "M03": TobbfogasosFeladat(D0=90.0, Dv=76.0, L=200.0, Ra_max=6.3),
    "M01": TobbfogasosFeladat(D0=60.0, Dv=52.0, L=150.0, Ra_max=3.2),
}


def main(argumentumok):
    warnings.simplefilter("ignore")
    modszer = "racs" if "--racs" in argumentumok else "ga"
    modellek = [a for a in argumentumok if not a.startswith("--")] or list(TOBBFOGAS_ESETEK)
    db = Adatbazis(ADATBAZIS)
    gazd = db.gazdasagi_alap()
    print(f"Módszer: {'szakaszonkénti rácskeresés' if modszer == 'racs' else 'genetikus algoritmus (4 változó)'}\n")

    for mid in modellek:
        feladat, szerszam = TOBBFOGAS_ESETEK[mid], db.szerszam(mid)
        print(f"=============== {szerszam.nev}  (D0 = {feladat.D0:g} → Dv = {feladat.Dv:g} mm, L = {feladat.L:g} mm, "
              f"Ra_max = {feladat.Ra_max} µm) ===============")
        for cel, nev in (("K", "Legkisebb költség"), ("t_d", "Legkisebb darabidő")):
            e = optimalizal_tobbfogas(feladat, szerszam, GEP, gazd, cel=cel, modszer=modszer,
                                      beallitas=GABeallitas(seed=1))
            if e is None:
                print(f"--- {nev}: nincs megengedett megoldás")
                continue
            t = e["fogasterv"]
            print(f"--- {nev}: K = {e['K']:.0f} Ft/db, t_d = {e['t_d']:.2f} min/db, Σt_L = {e['t_L']:.2f} min, "
                  f"elhasznált él = {e['elhasznalt_el']:.3f}   ({e['kiertekelesek']} kiértékelés)")
            print(f"    fogásterv: {t.n_nagyolo} × {t.ap_nagyolo:.3f} mm nagyoló + 1 × {t.ap_simito:g} mm simító")
            for s in e["figyelmeztetesek"]:
                print(f"    FIGYELEM: {s}")
            for p in e["fogasok"]:
                hatar = f"  tartomány határán: {p['tartomany_hataran']}" if p["tartomany_hataran"] else ""
                print(f"    {p['tipus']:<8} D = {p['D']:5.1f}  ap = {p['ap']:.3f}  vc = {p['vc']:6.1f}  f = {p['f']:.3f}  "
                      f"n = {p['n']:5.0f}  T = {p['T']:6.1f}  Pc = {p.get('Pc', float('nan')):.2f} kW  "
                      f"aktív: {p['aktiv_korlatok']}{hatar}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
