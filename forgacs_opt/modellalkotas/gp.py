"""Gauss-folyamat (GP) hibrid éltartam-modell: ln T = log-lineáris trend + GP-maradék (saját numpy-megvalósítás).

Elméleti alap: Rasmussen, C. E. – Williams, C. K. I. (2006): Gaussian Processes for Machine Learning. MIT Press –
Algorithm 2.1 (19. o.; Cholesky-alapú predikció és log-marginális likelihood), 2.7 „Incorporating explicit basis
functions” (27–29. o.; a trend β-ja „homályos” (vague) priorral kiintegrálva: (2.41)–(2.43), (2.45)), Matérn-kovariancia
(4.2, 84. o. körül), hiperparaméterek a marginális likelihood maximalizálásával (5. fejezet).

Bemenet: z = (ln x − átlag)/szórás a pontok szerint (változónként), bázis h(z) = [1, z_1, …, z_k] (= Taylor-trend).
Kovariancia: Matérn 5/2, változónkénti hosszskálával (ARD): k(r) = σ_f²(1 + √5 r + 5r²/3)·exp(−√5 r),
r² = Σ_d ((z_d − z'_d)/ℓ_d)²; zaj: σ_n²/w_i (w_i a pont súlya). Jelölések (R&W 2.7): K_y = K + diag(σ_n²/w),
A = H K_y⁻¹ Hᵀ, β̂ = A⁻¹ H K_y⁻¹ y,
    log p(y) = −½ (y − Hᵀβ̂)ᵀ K_y⁻¹ (y − Hᵀβ̂) − ½ log|K_y| − ½ log|A| − (n − p)/2 · log 2π      (2.45)
    ḡ(x*) = h*ᵀβ̂ + k*ᵀ K_y⁻¹ (y − Hᵀβ̂);   V[g*] = k** − k*ᵀ K_y⁻¹ k* + Rᵀ A⁻¹ R,  R = h* − H K_y⁻¹ k*   (2.41)
Az lnT_szoras egy új megfigyelés szórása: sqrt(V[g*] + σ_n²). A trend miatt a pontoktól távol a modell a log-lineáris
(Taylor-szerű) viselkedéshez tér vissza – a mért tartományon kívül fizikailag értelmes (a dolgozat érve).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from ..eltartam.modell import EltartamModell

S5 = np.sqrt(5.0)


def matern52(Z1, Z2, ell, sf2):
    d = (Z1[:, None, :] - Z2[None, :, :]) / ell
    r = np.sqrt(np.maximum(np.sum(d ** 2, axis=-1), 0.0))
    return sf2 * (1.0 + S5 * r + 5.0 * r ** 2 / 3.0) * np.exp(-S5 * r)


class _GPMag:
    def __init__(self, Z, y, w, ell, sf2, sn2):
        self.Z, self.y, self.w = Z, y, w
        self.ell, self.sf2, self.sn2 = ell, sf2, sn2
        n = len(y)
        self.H = np.column_stack([np.ones(n), Z]).T            # p × n
        Ky = matern52(Z, Z, ell, sf2) + np.diag(sn2 / w) + 1e-10 * np.eye(n)
        self.cho = cho_factor(Ky, lower=True)
        KiHt = cho_solve(self.cho, self.H.T)                    # n × p
        self.A = self.H @ KiHt
        self.A_cho = cho_factor(self.A + 1e-12 * np.eye(len(self.A)), lower=True)
        self.beta = cho_solve(self.A_cho, KiHt.T @ y)
        self.r = y - self.H.T @ self.beta
        self.alfa = cho_solve(self.cho, self.r)
        p = self.H.shape[0]
        logdetK = 2 * np.sum(np.log(np.diag(self.cho[0])))
        logdetA = 2 * np.sum(np.log(np.diag(self.A_cho[0])))
        self.lml = float(-0.5 * self.r @ self.alfa - 0.5 * logdetK - 0.5 * logdetA - 0.5 * (n - p) * np.log(2 * np.pi))

    def predikcio(self, Zs):
        Ks = matern52(self.Z, Zs, self.ell, self.sf2)           # n × m
        Hs = np.column_stack([np.ones(len(Zs)), Zs]).T          # p × m
        mu = Hs.T @ self.beta + Ks.T @ self.alfa
        v = cho_solve(self.cho, Ks)
        var = self.sf2 - np.sum(Ks * v, axis=0)
        R = Hs - self.H @ v
        var = var + np.sum(R * cho_solve(self.A_cho, R), axis=0)
        return mu, np.maximum(var, 0.0)


def _optimalizal(Z, y, w, seed=0, kezdopontok=8, kezdo=None):
    """Hiperparaméterek (ℓ, σ_f², σ_n²) a log-marginális likelihood maximumából. `kezdo`: meleg indítás (ℓ, σ_f², σ_n²)
    – ekkor ebből és az alap kezdőpontból indul (a hajtásonkénti újraoptimáláshoz a LOO-ban)."""
    n, k = Z.shape

    def nlml(th):
        try:
            return -_GPMag(Z, y, w, np.exp(th[:k]), np.exp(2 * th[k]), np.exp(2 * th[k + 1])).lml
        except (np.linalg.LinAlgError, ValueError):
            return 1e10

    hat = [(np.log(0.05), np.log(20.0))] * k + [(np.log(1e-3), np.log(5.0)), (np.log(1e-3), np.log(2.0))]
    rng = np.random.default_rng(seed)
    starts = [np.r_[np.zeros(k), np.log(0.3), np.log(0.2)]]
    if kezdo is not None:
        ell, sf2, sn2 = kezdo
        starts.append(np.clip(np.r_[np.log(ell), 0.5 * np.log(sf2), 0.5 * np.log(sn2)],
                              [a for a, _ in hat], [b for _, b in hat]))
    else:
        starts += [np.array([rng.uniform(a, b) for a, b in hat]) for _ in range(kezdopontok - 1)]
    legjobb = None
    for th0 in starts:
        r = minimize(nlml, th0, method="L-BFGS-B", bounds=hat)
        if legjobb is None or r.fun < legjobb.fun:
            legjobb = r
    th = legjobb.x
    return np.exp(th[:k]), float(np.exp(2 * th[k])), float(np.exp(2 * th[k + 1]))


class GPModell(EltartamModell):
    tipus = "Gauss-folyamat (hibrid: Taylor-trend + GP)"

    def __init__(self, lnT, lnX: np.ndarray, nevek: Sequence[str], suly=None, seed: int = 0, hiper=None):
        super().__init__(tuple(nevek))
        n, k = lnX.shape
        self.atlag = lnX.mean(axis=0)
        sd = lnX.std(axis=0)
        self.szoras = np.where(sd > 1e-12, sd, 1.0)
        self._Z = (lnX - self.atlag) / self.szoras
        self._y = np.asarray(lnT, float)
        self._w = np.ones(n) if suly is None else np.asarray(suly, float)
        self.ell, self.sf2, self.sn2 = hiper or _optimalizal(self._Z, self._y, self._w, seed)
        self._mag = _GPMag(self._Z, self._y, self._w, self.ell, self.sf2, self.sn2)
        self.n_pont = n
        self.leiras = (f"Gauss-folyamat (Taylor-trend + Matérn 5/2 maradék), {n} pontból; hosszskálák (normált ln-térben) "
                       + ", ".join(f"{nv}: {l:.2f}" for nv, l in zip(nevek, self.ell))
                       + f"; σ_f = {np.sqrt(self.sf2):.3f}, σ_n = {np.sqrt(self.sn2):.3f}").replace(".", ",")

    def _z(self, v):
        alak = np.broadcast(*[np.asarray(v[k], float) for k in self.valtozok]).shape
        L = np.stack([np.broadcast_to(np.log(np.asarray(v[k], float)), alak) for k in self.valtozok], axis=-1)
        return ((L - self.atlag) / self.szoras).reshape(-1, len(self.valtozok)), alak

    def lnT(self, v):
        Z, alak = self._z(v)
        mu, _ = self._mag.predikcio(Z)
        return mu.reshape(alak)

    def lnT_szoras(self, v):
        Z, alak = self._z(v)
        _, var = self._mag.predikcio(Z)
        return np.sqrt(var + self.sn2).reshape(alak)

    def loo(self, ujraoptimalas: bool = True):
        """Leave-one-out maradékok (y − a pont nélküli GP predikciója).
        ujraoptimalas=True (alap): a hiperparamétereket minden hajtásban a kihagyott pont NÉLKÜL újra optimálja (meleg
        indítás a teljes adat optimumából + az alap kezdőpont) – így a LOO-hiba méltányosan összevethető a log-lineáris
        modell (hajtásonként újraillesztett) LOO-hibájával. False: rögzített hiperparaméterek – optimista becslés
        (a D.10/2 „v1” futás így készült: a GP a hatványfüggvényes igazságnál 22–37%-ban tévesen választódott)."""
        n = len(self._y)
        e = np.empty(n)
        for i in range(n):
            m = np.arange(n) != i
            hiper = (_optimalizal(self._Z[m], self._y[m], self._w[m], kezdo=(self.ell, self.sf2, self.sn2))
                     if ujraoptimalas else (self.ell, self.sf2, self.sn2))
            g = _GPMag(self._Z[m], self._y[m], self._w[m], *hiper)
            e[i] = self._y[i] - g.predikcio(self._Z[[i]])[0][0]
        return e
