"""T2 teszteset: CRIF-programkimenet (Horváth–Somló 1979, 3.8. ábra)."""
import numpy as np
import pytest
from forgacs_opt import (TaylorModell, KienzleModell, Szerszam, Gep, Gazdasagi, Feladat, optimalizal)

KP = 9.80665
M = 0.27
TAYLOR = TaylorModell(Cv=500 * 0.8 ** 0.45, m=M, yv=0.48, xv=0.10)   # Cv = CTVB · VB^N
ERO = KienzleModell(kc11=165 * KP, mc=0.20, kappa_r_deg=90)
T_E = (1 / M - 1) * 70 / (10 + 3)          # a CRIF költségkonvenciója: K_S/K_M, t_cs nélkül
T_P = (1 / M - 1) * 2.0


def test_jellemzo_eltartamok():
    assert T_P == pytest.approx(5.41, abs=0.01)
    assert T_E == pytest.approx(14.56, abs=0.01)


@pytest.mark.parametrize("a, s, v, F_kg", [(2, 0.40, 317.9, 158.5), (3, 0.60, 251.2, 328.9),
                                           (4, 0.70, 226.7, 496.2), (5, 0.70, 221.7, 620.2)])
def test_sebesseg_es_ero(a, s, v, F_kg):
    assert TAYLOR.sebesseg(T_E, s, a) == pytest.approx(v, abs=0.2)
    assert ERO.ero(v, s, a) / KP == pytest.approx(F_kg, abs=0.5)


@pytest.mark.parametrize("cel, gazd, T_vart", [
    ("K", Gazdasagi(K_M=13, K_S=70, t_cs=0, t_mell=0), T_E),
    ("t_d", Gazdasagi(K_M=13, K_S=70, t_cs=2.0, t_mell=0), T_P)])
def test_optimalizalo_megtalalja_a_jellemzo_eltartamot(cel, gazd, T_vart):
    """Korlátok nélkül, rögzített előtolásnál az optimumnak a zárt képletes éltartamon kell lennie."""
    szerszam = Szerszam(eltartam=TAYLOR)
    gep = Gep(P_max=1e6, n_min=1, n_max=1e5, f_min=0.40, f_max=0.4001)
    e = optimalizal(Feladat(D=100.0, L=100.0, ap=2.0, tartomanyon_belul=False), szerszam, gep, gazd, cel=cel)
    assert e["T"] == pytest.approx(T_vart, rel=1e-2)
