"""RBF-interpoláció (simítással) az ln-térben – összevetési jelölt, bizonytalanság nélkül (scipy RBFInterpolator,
vékonylemez-spline kernel, lineáris polinomtaggal → távol a pontoktól log-lineáris viselkedés)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.interpolate import RBFInterpolator

from ..eltartam.modell import EltartamModell

SIMITASOK = (1e-3, 1e-2, 1e-1, 1.0)


class RBFModell(EltartamModell):
    tipus = "RBF-interpoláció"

    def __init__(self, lnT, lnX: np.ndarray, nevek: Sequence[str], simitas: float = None):
        super().__init__(tuple(nevek))
        self.atlag = lnX.mean(axis=0)
        sd = lnX.std(axis=0)
        self.szoras = np.where(sd > 1e-12, sd, 1.0)
        self._Z = (lnX - self.atlag) / self.szoras
        self._y = np.asarray(lnT, float)
        if simitas is None:            # a simítás LOO alapján a rácsról (a választott jelölt LOO-hibája így optimista)
            simitas = min(SIMITASOK, key=lambda s: np.mean(self._loo(s) ** 2))
        self.simitas = simitas
        self._rbf = RBFInterpolator(self._Z, self._y, kernel="thin_plate_spline", smoothing=simitas, degree=1)
        self.n_pont = len(self._y)
        self.leiras = f"RBF-interpoláció (vékonylemez-spline, simítás {simitas:g}), {self.n_pont} pontból".replace(".", ",")

    def _loo(self, simitas):
        n = len(self._y)
        e = np.empty(n)
        for i in range(n):
            m = np.arange(n) != i
            r = RBFInterpolator(self._Z[m], self._y[m], kernel="thin_plate_spline", smoothing=simitas, degree=1)
            e[i] = self._y[i] - r(self._Z[[i]])[0]
        return e

    def loo(self, beagyazott: bool = True):
        """LOO-maradékok. beagyazott=True (alap): a simítást minden hajtásban a kihagyott pont NÉLKÜL választja (beágyazott
        LOO) – méltányos összevetés a log-lineárissal; False: a teljes adaton választott simítással (optimista)."""
        if not beagyazott:
            return self._loo(self.simitas)
        n = len(self._y)
        e = np.empty(n)
        for i in range(n):
            m = np.arange(n) != i
            belso = RBFModell.__new__(RBFModell)
            belso._Z, belso._y = self._Z[m], self._y[m]
            s = min(SIMITASOK, key=lambda s: np.mean(belso._loo(s) ** 2))
            r = RBFInterpolator(self._Z[m], self._y[m], kernel="thin_plate_spline", smoothing=s, degree=1)
            e[i] = self._y[i] - r(self._Z[[i]])[0]
        return e

    def lnT(self, v):
        alak = np.broadcast(*[np.asarray(v[k], float) for k in self.valtozok]).shape
        L = np.stack([np.broadcast_to(np.log(np.asarray(v[k], float)), alak) for k in self.valtozok], axis=-1)
        Z = ((L - self.atlag) / self.szoras).reshape(-1, len(self.valtozok))
        return self._rbf(Z).reshape(alak)
