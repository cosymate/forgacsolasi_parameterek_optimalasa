"""Regressziós teszt: a program fő számai gépi pontossággal egyeznek a rögzített „arany” kimenettel
(tesztek/arany.json, a MUNKACSOMAG A1 refaktor előtt rögzítve). Szándékos viselkedésváltozás után újragenerálandó:
python tesztek/arany_kimenet.py"""
import json
import math
import pathlib

from arany_kimenet import kimenet

RELATIV = 1e-10


def _osszevet(regi, uj, ut, hibak):
    if isinstance(regi, dict):
        if set(regi) != set(uj):
            hibak.append(f"{ut}: kulcsok eltérnek ({sorted(set(regi) ^ set(uj))})")
        for k in regi.keys() & uj.keys():
            _osszevet(regi[k], uj[k], f"{ut}/{k}", hibak)
    elif isinstance(regi, list):
        if len(regi) != len(uj):
            hibak.append(f"{ut}: hossz {len(regi)} ≠ {len(uj)}")
        for i, (a, b) in enumerate(zip(regi, uj)):
            _osszevet(a, b, f"{ut}[{i}]", hibak)
    elif isinstance(regi, float) and isinstance(uj, (int, float)) and not isinstance(uj, bool):
        if not math.isclose(regi, uj, rel_tol=RELATIV, abs_tol=1e-12):
            hibak.append(f"{ut}: {regi!r} ≠ {uj!r}")
    elif regi != uj:
        hibak.append(f"{ut}: {regi!r} ≠ {uj!r}")


def test_arany_kimenet():
    regi = json.loads((pathlib.Path(__file__).parent / "arany.json").read_text(encoding="utf-8"))
    uj = json.loads(json.dumps(kimenet(), ensure_ascii=False))
    hibak = []
    _osszevet(regi, uj, "", hibak)
    assert not hibak, "\n".join(hibak[:30])
