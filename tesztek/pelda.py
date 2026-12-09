"""Bemutató futtatás: optimum mindkét célfüggvényre és a hatékonyságnövelés három referenciához képest.
A gépadatok példaértékek; a gazdasági alapértékek az adatbázis Gazdasagi lapjáról jönnek.

    python pelda.py               # mindhárom eset, rácskereséssel
    python pelda.py --ga M03      # egy eset, genetikus algoritmussal
"""
import sys
import warnings
from forgacs_opt import Adatbazis, Gep, Feladat, GABeallitas, optimalizal, referencia

ADATBAZIS = "adat/adatbazis_kitoltve.xlsx"
GEP = Gep(P_max=7.5, eta=0.8, n_min=50, n_max=3000, f_min=0.05, f_max=0.6)
ESETEK = {   # modell: feladat (a fogásmélység a modell érvényességi tartományán belül)
    "M04": Feladat(D=60.0, L=150.0, ap=1.0, Ra_max=3.2),
    "M03": Feladat(D=80.0, L=200.0, ap=2.5, Ra_max=6.3),
    "M01": Feladat(D=60.0, L=150.0, ap=1.5, Ra_max=3.2),
}


def main(argumentumok):
    warnings.simplefilter("ignore")
    modszer = "ga" if "--ga" in argumentumok else "racs"
    opciok = {"beallitas": GABeallitas(seed=1)} if modszer == "ga" else {}
    modellek = [a for a in argumentumok if not a.startswith("--")] or list(ESETEK)

    db = Adatbazis(ADATBAZIS)
    gazd = db.gazdasagi_alap()
    print(f"Módszer: {'genetikus algoritmus' if modszer == 'ga' else 'rácskeresés'}")
    print(f"Gazdasági alapértékek: K_M = {gazd.K_M:.1f} Ft/min, K_S = {gazd.K_S:.0f} Ft/él, "
          f"t_cs = {gazd.t_cs} min, t_mell = {gazd.t_mell} min\n")

    for mid in modellek:
        szerszam, feladat = db.szerszam(mid), ESETEK[mid]
        vc_k, f_k = db.katalogus_referencia(mid)
        print(f"=============== {szerszam.nev}  (ap = {feladat.ap} mm, Ra_max = {feladat.Ra_max} µm) ===============")
        for cel, nev in (("K", "Legkisebb költség"), ("t_d", "Legkisebb darabidő")):
            e = optimalizal(feladat, szerszam, GEP, gazd, cel=cel, modszer=modszer, **opciok)
            if e is None:
                print(f"--- {nev}: nincs megengedett megoldás")
                continue
            print(f"--- {nev}: vc = {e['vc']:.1f} m/min, f = {e['f']:.3f} mm/ford, T = {e['T']:.2f} min, "
                  f"K = {e['K']:.0f} Ft/db, t_d = {e['t_d']:.2f} min/db   ({e['kiertekelesek']} kiértékelés)")
            print(f"    aktív korlátok: {e['aktiv_korlatok']}  tartomány határán: {e['tartomany_hataran']}")
            refs = [referencia.katalogus(vc_k, f_k, feladat, szerszam, GEP, gazd),
                    referencia.tartomany_kozep(feladat, szerszam, GEP, gazd),
                    referencia.klasszikus(feladat, szerszam, GEP, gazd, cel=cel)]
            for r in referencia.osszehasonlit(e, refs, cel):
                jel = ("" if not r["korrigalt"] else
                       f"  [korrigálva, eredetileg vc = {r['eredeti_vc']:.1f}, f = {r['eredeti_f']:.3f}: "
                       + ", ".join(r["eredeti_megsertett"]) + "]")
                print(f"    vs {r['nev']:<17} vc = {r['vc']:6.1f}, f = {r['f']:.3f}: "
                      f"{cel} = {r[cel]:8.2f} → megtakarítás {r['megtakaritas_%']:5.1f}%{jel}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
