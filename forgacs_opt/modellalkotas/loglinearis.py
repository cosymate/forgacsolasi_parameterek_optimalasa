"""Log-lineáris (Taylor-család) modell a pontokból: ln T = b0 + Σ b_i·ln v_i, súlyozott legkisebb négyzetekkel.

A szabványos irány (ISO 3685:1993 F melléklet): az eltérések ln T irányában; az ismétléseket nem átlagoljuk.
Kimenet a paramétereken túl: kovarianciamátrix, maradék-szórás s, szabadságfok, F-próba (a modell szignifikanciája),
R², és a predikciós szórás egy új pontban: s·sqrt(1 + x0ᵀ(XᵀWX)⁻¹x0) (t-eloszlású predikciós intervallum alapja).
Leave-one-out (LOO) maradékok zárt alakban, a kalapmátrixszal: e_(i) = e_i / (1 − h_ii).
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy import stats

from ..eltartam.modell import LoglinModell


class PontLoglin(LoglinModell):
    tipus = "log-lineáris (pontokból)"

    def __init__(self, b0, b, cov, s, df, F, p_ertek, R2, X_mean_inv, n_pont, doboz=None):
        super().__init__(b0, b, doboz)
        self.cov, self.s, self.df, self.F, self.p_ertek, self.R2 = cov, s, df, F, p_ertek, R2
        self._XtWX_inv = X_mean_inv
        self.n_pont = n_pont
        t = self.taylor_alak()
        tay = (f"; Taylor-alak: m = {t[0]:.4f}, C = {t[1]:.4g}" + "".join(f", y_{k} = {y:.4f}" for k, y in t[2].items())
               if t else "")
        self.leiras = (f"log-lineáris (Taylor-család), {n_pont} pontból: ln T = {b0:.4f}"
                       + "".join(f" {'+' if c >= 0 else '−'} {abs(c):.4f}·ln {k}" for k, c in b.items())
                       + tay + (f"; s(ln T) = {s:.3f}" if s is not None else "")).replace(".", ",")

    def _x0(self, v):
        alak = np.broadcast(*[np.asarray(v[k], float) for k in self.b]).shape
        return np.stack([np.ones(alak)] + [np.broadcast_to(np.log(np.asarray(v[k], float)), alak) for k in self.b],
                        axis=-1)

    def lnT_szoras(self, v):
        if self.s is None:
            return None
        x0 = self._x0(v)
        q = np.einsum("...i,ij,...j->...", x0, self._XtWX_inv, x0)
        return self.s * np.sqrt(1.0 + q)

    def parameter_ki(self, szint: float = 0.95):
        """A b-együtthatók konfidenciaintervallumai (t-eloszlás, ISO 3685 F.5)."""
        if self.s is None or self.df <= 0:
            return None
        t = stats.t.ppf(0.5 + szint / 2, self.df)
        nevek = ["b0", *self.b]
        ertek = [self.b0, *self.b.values()]
        se = np.sqrt(np.diag(self.cov))
        return {n: (e - t * s_, e + t * s_) for n, e, s_ in zip(nevek, ertek, se)}


def illeszt(lnT, lnX: np.ndarray, nevek: Sequence[str], suly=None):
    """lnT: (n,), lnX: (n, k) a változók logaritmusa. Visszaad: (PontLoglin, LOO-maradékok (n,))."""
    n, k = lnX.shape
    X = np.column_stack([np.ones(n), lnX])
    w = np.ones(n) if suly is None else np.asarray(suly, float)
    if np.linalg.matrix_rank(X) < k + 1:
        raise ValueError("A log-lineáris modell nem illeszthető: a pontok nem határozzák meg az összes változó hatását.")
    Wx = X * w[:, None]
    XtWX_inv = np.linalg.inv(X.T @ Wx)
    beta = XtWX_inv @ (Wx.T @ lnT)
    e = lnT - X @ beta
    df = n - (k + 1)
    s = float(np.sqrt(np.sum(w * e ** 2) / df)) if df > 0 else None
    cov = (s ** 2 if s else 0.0) * XtWX_inv
    # kalapmátrix átló a súlyozott esetben: h_ii = w_i · x_iᵀ (XᵀWX)⁻¹ x_i
    h = w * np.einsum("ij,jk,ik->i", X, XtWX_inv, X)
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = np.where(h < 1 - 1e-10, e / (1 - h), np.nan)
    sst = np.sum(w * (lnT - np.average(lnT, weights=w)) ** 2)
    sse = np.sum(w * e ** 2)
    R2 = float(1 - sse / sst) if sst > 0 else None
    F = p = None
    if df > 0 and k > 0 and sse > 0:
        F = float(((sst - sse) / k) / (sse / df))
        p = float(stats.f.sf(F, k, df))
    mod = PontLoglin(beta[0], dict(zip(nevek, beta[1:])), cov, s, df, F, p, R2, XtWX_inv, n)
    return mod, loo
