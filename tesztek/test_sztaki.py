"""T1 teszteset: Somló (SZTAKI Tanulmányok 136/1982) 97–103. o. kézi optimálási példája.
Elvárt eredmény: s = 0,35 mm/ford; n = 377 (a = 2 mm) ill. 319,6 1/min (a = 5 mm); T = 26 min."""
import pytest
from forgacs_opt import (TaylorModell, HatvanyEroModell, Szerszam, ForgacstoresiAblak,
                         Gep, Gazdasagi, Feladat, optimalizal)

SZERSZAM = Szerszam(
    eltartam=TaylorModell(Cv=445.6, m=0.20, yv=0.35, xv=0.18),
    ero=HatvanyEroModell(CF=1330, xF=1.0, yF=0.75, zF=-0.15),
    ablak=ForgacstoresiAblak(f_also=0.096, f_felso=0.287, kitevo=0.6),   # 6. és 7. korlát
)
# A 9. (teljesítmény-) korlát normált alakja 7,5 kW forgácsolási teljesítménynek felel meg.
GEP = Gep(P_max=11.0, eta=7.5 / 11.0, n_min=63, n_max=1400, f_min=0.01, f_max=0.35, F_max=6000)
# C_T = t_cs + K_S/K_M = 6,5 min  →  K_M = 1, K_S = 6,5, t_cs = 0
GAZD = Gazdasagi(K_M=1.0, K_S=6.5, t_cs=0.0, t_mell=0.0)


@pytest.mark.parametrize("ap, n_vart", [(2.0, 377.0), (5.0, 319.62)])
def test_sztaki_pelda(ap, n_vart):
    feladat = Feladat(D=250.0, L=100.0, ap=ap, tartomanyon_belul=False)
    e = optimalizal(feladat, SZERSZAM, GEP, GAZD, cel="K")
    assert e["f"] == pytest.approx(0.35, rel=1e-3)
    assert e["n"] == pytest.approx(n_vart, rel=5e-3)
    assert e["T"] == pytest.approx(26.0, rel=1e-2)
    assert "f_max" in e["aktiv_korlatok"]


def test_klasszikus_referencia_egyezik_az_optimummal():
    """A SZTAKI-példában a sebességet nem korlátozza semmi, ezért a klasszikus módszer
    (legnagyobb előtolás + gazdaságos éltartam) ugyanazt adja, mint a teljes optimalizálás."""
    from forgacs_opt import referencia
    feladat = Feladat(D=250.0, L=100.0, ap=2.0, tartomanyon_belul=False)
    e = optimalizal(feladat, SZERSZAM, GEP, GAZD, cel="K")
    k = referencia.klasszikus(feladat, SZERSZAM, GEP, GAZD, cel="K")
    assert k["T"] == pytest.approx(26.0, rel=1e-6)
    assert k["K"] == pytest.approx(e["K"], rel=1e-3)
