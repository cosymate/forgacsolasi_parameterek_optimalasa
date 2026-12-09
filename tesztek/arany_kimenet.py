"""„Arany” kimenet: a program fő számai rögzített bemenetekkel és seeddel (regressziós alap a refaktorokhoz).

    python tesztek/arany_kimenet.py      # a tesztek/arany.json újragenerálása (CSAK szándékos viselkedésváltozás után!)

A tesztek/test_arany.py ezt hasonlítja össze a rögzített JSON-nal gépi pontossággal.
"""
import json
import pathlib
import sys
import warnings

GYOKER = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GYOKER))
sys.path.insert(0, str(GYOKER / "tesztek"))

MEZOK = ("vc", "f", "n", "T", "t_L", "K", "t_d", "Fc", "Pc", "M", "Ra")


def _pont(e):
    if e is None:
        return None
    d = {k: float(e[k]) for k in MEZOK if k in e}
    d["aktiv"] = sorted(e.get("aktiv_korlatok", []))
    for k in ("kiertekelesek", "generaciok"):
        if k in e:
            d[k] = int(e[k])
    return d


def kimenet():
    import numpy as np
    from forgacs_opt import (Adatbazis, Feladat, Gep, GABeallitas, Szerszam, TobbfogasosFeladat, ertekel,
                             optimalizal, optimalizal_tobbfogas, referencia)
    from forgacs_opt.erzekenyseg import tornado
    from pelda import ESETEK, GEP
    from pelda_tobbfogas import TOBBFOGAS_ESETEK
    from test_sztaki import SZERSZAM as T1_SZ, GEP as T1_GEP, GAZD as T1_GAZD
    from test_crif import TAYLOR as CRIF_TAYLOR
    from forgacs_opt.folyamat import Gazdasagi

    warnings.simplefilter("ignore")
    db = Adatbazis(str(GYOKER / "adat" / "adatbazis_kitoltve.xlsx"))
    gazd = db.gazdasagi_alap()
    ki = {}

    # egy fogás: rács és GA, referenciák
    for mid, fe in ESETEK.items():
        sz = db.szerszam(mid)
        vc_k, f_k = db.katalogus_referencia(mid)
        for cel in ("K", "t_d"):
            ki[f"egy/{mid}/{cel}/racs"] = _pont(optimalizal(fe, sz, GEP, gazd, cel=cel))
            ki[f"egy/{mid}/{cel}/ga"] = _pont(optimalizal(fe, sz, GEP, gazd, cel=cel, modszer="ga",
                                                          beallitas=GABeallitas(seed=1)))
            for r in (referencia.katalogus(vc_k, f_k, fe, sz, GEP, gazd), referencia.tartomany_kozep(fe, sz, GEP, gazd),
                      referencia.klasszikus(fe, sz, GEP, gazd, cel=cel)):
                if r:
                    ki[f"ref/{mid}/{cel}/{r['nev']}"] = {k: float(r[k]) for k in ("vc", "f", "K", "t_d", "T")}

    # többfogás
    for mid, fe in TOBBFOGAS_ESETEK.items():
        sz = db.szerszam(mid)
        for cel in ("K", "t_d"):
            for modszer in ("racs", "ga"):
                e = optimalizal_tobbfogas(fe, sz, GEP, gazd, cel=cel, modszer=modszer, beallitas=GABeallitas(seed=1))
                ki[f"tobb/{mid}/{cel}/{modszer}"] = {
                    "K": e["K"], "t_d": e["t_d"], "terv": e["fogasterv"].leiras, "kiertekelesek": e["kiertekelesek"],
                    "fogasok": [_pont(p) for p in e["fogasok"]],
                    "alternativak": [[a["fogasterv"], a[cel]] for a in e.get("alternativak", [])]}
    ki["tobb/M03/80-74"] = _pont(optimalizal_tobbfogas(TobbfogasosFeladat(D0=80, Dv=74, L=200, Ra_max=6.3),
                                                       db.szerszam("M03"), GEP, gazd, modszer="racs")["fogasok"][0])

    # irodalmi tesztesetek
    for ap in (2.0, 5.0):
        fe = Feladat(D=250.0, L=100.0, ap=ap, tartomanyon_belul=False)
        ki[f"T1/{ap}/racs"] = _pont(optimalizal(fe, T1_SZ, T1_GEP, T1_GAZD))
        ki[f"T1/{ap}/ga"] = _pont(optimalizal(fe, T1_SZ, T1_GEP, T1_GAZD, modszer="ga", beallitas=GABeallitas(seed=1)))
    gep = Gep(P_max=1e6, n_min=1, n_max=1e5, f_min=0.40, f_max=0.4001)
    ki["T2/K"] = _pont(optimalizal(Feladat(D=100.0, L=100.0, ap=2.0, tartomanyon_belul=False), Szerszam(eltartam=CRIF_TAYLOR),
                                   gep, Gazdasagi(K_M=13, K_S=70, t_cs=0, t_mell=0)))

    # egy pont teljes kiértékelése
    e = ertekel(200.0, 0.3, ESETEK["M03"], db.szerszam("M03"), GEP, gazd)
    ki["pont/M03"] = {k: float(e[k]) for k in MEZOK if k in e}
    ki["pont/M03/kihasznaltsag"] = {k: float(v) for k, v in e["kihasznaltsag"].items()}
    V, F = np.meshgrid(np.geomspace(100, 500, 7), np.geomspace(0.1, 0.6, 5))
    e = ertekel(V, F, ESETEK["M04"], db.szerszam("M04"), GEP, gazd)
    ki["racs/M04"] = {k: np.asarray(e[k], dtype=float).ravel().tolist() for k in ("T", "K", "t_d", "Ra", "sertes")}
    ki["racs/M04/ok"] = np.asarray(e["ok"]).ravel().tolist()

    # gyakorlati korlátok, rögzített éltartam, érzékenység
    ki["korlat/Tmin"] = _pont(optimalizal(Feladat(D=60, L=150, ap=1.0, Ra_max=3.2, T_min=15), db.szerszam("M04"), GEP,
                                          gazd, cel="t_d"))
    ki["korlat/vfmax"] = _pont(optimalizal(Feladat(D=60, L=150, ap=1.5, Ra_max=3.2), db.szerszam("M01"),
                                           Gep(P_max=7.5, eta=0.8, n_min=50, n_max=3000, f_min=0.05, f_max=0.6,
                                               vf_max=250.0), gazd, cel="t_d"))
    gep_tg = Gep(P_max=25, eta=0.8, n_min=50, n_max=4000, f_min=0.05, f_max=0.6, M_max=200)
    r = referencia.rogzitett_eltartam(ESETEK["M03"], db.szerszam("M03"), gep_tg, gazd, T=20)
    ki["rogzitett/M03/20"] = {k: float(r[k]) for k in ("vc", "f", "K", "t_d", "T")}
    # éltartam-variánsok (MUNKACSOMAG A2–A3; 2026-10-05-én hozzáadva, a régi kulcsok változatlanok)
    for cel in ("K", "t_d"):
        ki[f"variant/M20/{cel}/racs"] = _pont(optimalizal(ESETEK["M03"], db.szerszam("M20"), gep_tg, gazd, cel=cel))
        ki[f"variant/M20/{cel}/ga"] = _pont(optimalizal(ESETEK["M03"], db.szerszam("M20"), gep_tg, gazd, cel=cel,
                                                        modszer="ga", beallitas=GABeallitas(seed=1)))
        ki[f"variant/M06/{cel}/racs"] = _pont(optimalizal(Feladat(D=60, L=150, ap=0.5), db.szerszam("M06"), gep_tg,
                                                          gazd, cel=cel))
    t = tornado(ESETEK["M03"], db.szerszam("M03"), GEP, gazd, cel="K")
    ki["tornado/M03/K"] = [[s.tenyezo, s.szint, None if s.d_cel_pct != s.d_cel_pct else float(s.d_cel_pct)]
                           for s in t.itertuples()]
    return ki


if __name__ == "__main__":
    cel = GYOKER / "tesztek" / "arany.json"
    cel.write_text(json.dumps(kimenet(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Mentve: {cel.relative_to(GYOKER)}")
