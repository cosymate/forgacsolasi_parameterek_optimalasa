"""Az új parancssor (D-terv D.8): python -m forgacs_opt feladat.json [--json ki.json] [--abra mappa]"""
from __future__ import annotations

import argparse
import warnings

from .feladatleiro import betolt
from .kimenet import CEL_NEV, eredmeny, json_ba


# D7 (2026-11-26): a műveletelemre vonatkozó értékek „Ft” és „min” egységgel; „/db” csak a munkadarab-összesítésben
JEL = {"K_m": "K_e", "t_m": "t_e", "K": "K_e + K_M·t_mell", "t_d": "t_e + t_mell"}


def _sz(x, t=2):
    return f"{x:,.{t}f}".replace(",", " ").replace(".", ",")


def _munkadarab(d, a):
    from .munkadarab import betolt_munkadarab
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = betolt_munkadarab(d, a.megoldo or "auto")
    print(f"Munkadarab: {len(r['muveletelemek'])} műveletelem, mellékidő {_sz(r['t_mell'])} min/db")
    for e in r["muveletelemek"]:
        k, t = e["K_m"], e["t_m"]
        print(f"  {e['sorszam']}. {e['muveletelem']}{' – ' + e['nev'] if e['nev'] else ''}: "
              + (f"költségoptimum K_e = {_sz(k['K_m'])} Ft" if k else "nincs megoldás") + "; "
              + (f"időoptimum t_e = {_sz(t['t_m'], 3)} min" if t else "nincs megoldás"))
    if "K_darab" in r:
        print(f"Darabköltség (a költségoptimumokkal): {_sz(r['K_darab'])} Ft/db, darabidő ekkor {_sz(r['t_darab_koltsegoptimumban'], 3)} min/db")
    if "t_darab" in r:
        print(f"Darabidő (az időoptimumokkal): {_sz(r['t_darab'], 3)} min/db, darabköltség ekkor {_sz(r['K_darab_idooptimumban'])} Ft/db")
    for f in r["figyelmeztetesek"]:
        print(f"FIGYELEM: {f}")
    if a.json:
        from .kimenet import json_ba
        json_ba(r, a.json)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m forgacs_opt", description="Forgácsolási paraméterek optimálása "
                                "tetszőleges műveletelemre, a felhasználó éltartam-összefüggésével (képlet vagy pontok).")
    p.add_argument("feladat", help="feladatleíró JSON (séma: forgacs_opt/feladatleiro.py; példák: peldak/)")
    p.add_argument("--json", help="az eredmény mentése JSON-ba")
    p.add_argument("--abra", help="ábrák mentése ebbe a mappába (png + pdf)")
    p.add_argument("--megoldo", choices=("auto", "ga", "pso", "egzakt"), help="felülírja a fájl beállítását")
    a = p.parse_args(argv)
    import json
    from pathlib import Path
    d = json.loads(Path(a.feladat).read_text(encoding="utf-8"))
    if "muveletelemek" in d:                       # D7: több műveletelem egy munkadarabon
        return _munkadarab(d, a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fel, me, ref, megoldo, uzenet = betolt(a.feladat)
        from .kimenet import modell_info
        e = eredmeny(fel, a.megoldo or megoldo, ref, modell_info=modell_info(me))
    print(f"Műveletelem: {fel.muveletelem.nev}")
    print(f"Éltartam-modell: {fel.eltartam.leiras}")
    if me is not None:
        print(me.osszefoglalo()[["jelölt", "választható", "választott", "loo_rmse", "loo_atlag_pct", "loo_median_pct"]]
              .to_string(index=False, float_format=lambda x: _sz(x, 3)))
    for u in uzenet:
        print(f"MEGJEGYZÉS: {u}")
    for cel in ("K_m", "t_m"):
        o = e["optimumok"][cel]
        pf = e["portfolio"][cel]
        print(f"\n► {CEL_NEV[cel].capitalize()}")
        if o is None:
            print("    nincs megengedett megoldás")
            continue
        x = ", ".join(f"{v.nev} = {_sz(o[v.nev], 3 if v.nev != 'vc' else 1)} {v.egyseg}" for v in fel.muveletelem.valtozok)
        sav = f" (±1 szórás: {_sz(o['T_sav'][0], 1)}–{_sz(o['T_sav'][1], 1)})" if "T_sav" in o else ""
        print(f"    {x}; T = {_sz(o['T'], 1)} min{sav}")
        print(f"    a műveletelemre eső költség K_e = {_sz(o['K_m'])} Ft, idő t_e = {_sz(o['t_m'], 3)} min")
        if fel.gazd.t_mell:
            print(f"    mellékidővel együtt (műveletelemre): K_e + K_M·t_mell = {_sz(o['K'])} Ft, "
                  f"t_e + t_mell = {_sz(o['t_d'], 3)} min (ha a darabon csak ez az egy műveletelem készül, ez egyben "
                  "a darabköltség és a darabidő)")
        print(f"    aktív korlátok: {', '.join(o['aktiv_korlatok']) or '–'}")
        print(f"    {pf['indoklas']}" + (f"; {pf['egyezes']}" if pf["egyezes"] else ""))
    if "referencia" in e:
        r = e["referencia"]
        print(f"\nJelenlegi beállítás (műveletelemre): K_e = {_sz(r['K_m'])} Ft, t_e = {_sz(r['t_m'], 3)} min, "
              f"T = {_sz(r['T'], 1)} min")
        for k, v in r["valtozas_pct"].items():
            print(f"    optimum vs jelenlegi, {JEL.get(k, k)}: {v:+.1f}%".replace(".", ","))
    for f in e["figyelmeztetesek"]:
        print(f"FIGYELEM: {f}")
    for i, j in enumerate(e.get("javasolt_probak", []), 1):
        x = ", ".join(f"{v.nev} = {_sz(j[v.nev], 1 if v.nev == 'vc' else 3)}" for v in fel.muveletelem.valtozok
                      if v.nev in j)
        szoras = f", σ(ln T) = {_sz(j['lnT_szoras'], 3)}" if j.get("lnT_szoras") is not None else ""
        tobblet = f"{j['K_m_tobblet_pct']:+.1f}".replace(".", ",")
        print(f"Javasolt következő próba {i}: {x} (várható T = {_sz(j['T'], 1)} min{szoras}, "
              f"költségtöbblet {tobblet}%; {j.get('indok', '')})")
    if a.json:
        json_ba(e, a.json)
        print(f"\nEredmény mentve: {a.json}")
    if a.abra:
        from .abrak_d import mind
        for f in mind(fel, e, me, a.abra):
            print(f"Ábra: {f}")
    return 0
