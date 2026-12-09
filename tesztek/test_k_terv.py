"""K-terv (2026-11-29): a program ábrái és táblázatai a képernyőképekhez – kiugró-gyanús pontok, a 3. lépés előnézetének
átszámított pontjai, tizedesvessző az ábrákon."""
import json
import warnings

import matplotlib.pyplot as plt
import pytest

from forgacs_opt import abrak_d
from forgacs_opt.feladatleiro import betolt
from forgacs_opt.peldak import pelda
from felulet.allapot import betoltheto, tisztit

warnings.simplefilter("ignore")


@pytest.fixture(scope="module")
def m03():
    d = pelda("m03_pontok")
    fd = betoltheto(d)
    fel, me, ref, mg, uz = betolt(tisztit(fd))
    return fd, fel, me


def test_kiugro_pontok_ismetlessel(m03):
    from felulet.lepesek.eredmeny import _kiugro_pontok
    _, fel, me = m03
    t = _kiugro_pontok(me, fel)
    assert len(t) == 3
    elso = t.iloc[0]
    assert elso["sor a ponttáblában"] == 17 and elso["mért T, min"] == "4,64"
    assert "10,74 (22. sor)" in elso["ismétlés (azonos beállítás): mért T, min"]


def test_elonezet_atszamitott_pontok(m03):
    from felulet.komponensek import osszefoglalo
    fd, fel, me = m03
    d = tisztit(fd)
    d["gazdasagi"] = {"K_M": 1.0, "K_S": 1.0, "t_cs": 1.0}
    d.pop("felulet", None)
    e = osszefoglalo._elonezet(json.dumps(d, sort_keys=True, default=str))
    assert e["pontok"]["fo"] == "vc" and e["pontok"]["T_at"] is not None     # a pontok f-ben és ap-ben is különböznek
    assert e["gorbe"]["rogzitett"]["ap"] == 2.5
    fig = osszefoglalo.abra(e)
    assert fig is not None
    plt.close(fig)


def test_abrak_tizedesvesszo(m03):
    _, fel, me = m03
    fig = abrak_d.loo_abra(me)
    fig.canvas.draw()
    cimkek = [t.get_text() for t in fig.axes[0].get_xticklabels() if t.get_text()]
    assert any("," in c for c in cimkek) and not any("." in c for c in cimkek)
    plt.close(fig)
