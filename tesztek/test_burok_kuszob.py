"""S47 (CLAUDE.md, 2026-11-24): a konvex burok pontszám-küszöbe – a működés nem változott, csak az indoklás került a kódba.
Burok csak ≥ k + 2 pontnál (k = a változó tengelyek száma); kevesebb pontnál, vagy ha a pontok egy alacsonyabb dimenziós
síkba esnek, érvényességi tartományként csak a doboz marad, üzenettel."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgacs_opt.modellalkotas.valasztas import _burok_es_doboz     # noqa: E402
from forgacs_opt.modellek import Burok                               # noqa: E402

KEVES = "Kevés pont a konvex burokhoz – érvényességi tartományként csak a doboz."


def _futtat(V):
    m, uz = SimpleNamespace(doboz=None, burok=None), []
    _burok_es_doboz(m, {k: np.asarray(v, float) for k, v in V.items()}, uz)
    return m, uz


def test_keves_pont_csak_doboz():
    """Két változó, k + 1 = 3 pont: a burok matematikailag előállna (háromszög), a küszöb (k + 2) mégis csak a dobozt
    engedi; 4 pontnál már burok van."""
    V3 = {"vc": [150.0, 300.0, 200.0], "f": [0.2, 0.25, 0.4]}
    assert Burok.pontokbol(**V3) is not None                         # a burok maga előállna
    m, uz = _futtat(V3)
    assert m.burok is None and uz == [KEVES]
    assert m.doboz == {"vc": (150.0, 300.0), "f": (0.2, 0.4)}
    m4, uz4 = _futtat({"vc": [150.0, 300.0, 200.0, 250.0], "f": [0.2, 0.25, 0.4, 0.3]})
    assert m4.burok is not None and not uz4


def test_egy_sikba_eso_pontok_csak_doboz():
    """Két változó, 5 pont, de log-térben egy egyenesen (f = c·vc^0,5): nincs kétdimenziós burok → csak doboz, üzenettel."""
    vc = np.array([150.0, 180.0, 220.0, 260.0, 300.0])
    m, uz = _futtat({"vc": vc, "f": 0.02 * vc ** 0.5})
    assert m.burok is None and len(uz) == 1 and "alacsonyabb dimenziós síkban" in uz[0] and "csak a doboz" in uz[0]
