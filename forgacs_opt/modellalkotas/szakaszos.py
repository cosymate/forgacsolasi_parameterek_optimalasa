"""Szakaszos Taylor-modell (R-terv R2; konzultáció 2026-10-27: „pontcsoportonként több görbe, ezekből egy összetett görbe”).

Különböző sebességtartományokban más kopásmechanizmus dominálhat, ezért a Taylor-egyenes meredeksége (m) szakaszonként
eltérhet. Modell (ln-térben, folytonos töréspontokkal a vágósebesség – általánosan a FŐ VÁLTOZÓ, D4/S58 – mentén; csuklós „(x − t)₊” bázis – ESL 322. o.):

    ln T = b0 + Σ_k b_k·ln v_k + Σ_j c_j · max(0, ln vc − τ_j)          j = 1 … n_b (n_b = 1 vagy 2 töréspont)

A j-edik szakaszban a vc-meredekség b_vc + Σ_{i ≤ j} c_i → a szakasz Taylor-kitevője m_j = −1/meredekség.

Paraméterszám (CLAUDE.md X1, X1b, 2026-11-17): K = 1 + k + 3·n_b + 1 – tengelymetszet, k meredekség, töréspontonként 1 a
c_j-re és 2 a hely kiválasztásáért (ESL, Hastie–Tibshirani–Friedman 2009, 325. o.: M = r + cK, additív modellnél c = 2;
átvitele az AICc-be SAJÁT – sajat_dontesek_jegyzet S1, S2), valamint a σ² (Burnham–Anderson 2004, 269. o.: „K must be the total
number of parameters in the model, including the intercept and σ²”).
Illesztés: rögzített töréspontoknál súlyozott legkisebb négyzetek; a töréspontok helye rácson (a mért vc-k felezőpontjai,
legfeljebb MAX_JELOLT hely; szakaszonként legalább MIN_PONT KÜLÖNBÖZŐ pont – SAJÁT, S18). A töréspontok számát az AICc dönti el
(Burnham–Anderson 2004, 270. o.: AICc = −2 log L + 2K + 2K(K + 1)/(n − K − 1); LKN esetén −2 log L → n·log(σ̂²), σ̂² = SSE_w/n,
269. o.), CSAK a választhatósági kapun (n ≥ 2K, SAJÁT – S3) átjutó töréspontszámok közül (SAJÁT – S4).
LOO (méltányos): minden hajtásban a TELJES eljárás – töréspont-hely ÉS töréspontszám – újra (ESL 246. o.: „cross-validation must
be applied to the entire sequence of modeling steps”).
Bizonytalanság: nemparaméteres bootstrap, B = 200 visszatevéses minta, mindegyiken a teljes eljárás (ESL 261–264. o.; B = 200:
264. o.). σ²_pred(x) = Var*(ln T*(x)) + SSE_w/(n − M), M = 1 + k + 3·n_b (ESL 325. o. effektív paraméterszáma) – a két tag
összeadása SAJÁT (S9). A mintán a „szakaszonként ≥ MIN_PONT pont” a KÜLÖNBÖZŐ pontokra számolva, a kapu az eredeti pontszámmal
(SAJÁT – S9e); a nem illeszthető minta kimarad, < 80 % sikeres mintánál a modell jelzi (S9a).
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..eltartam.modell import EltartamModell

MIN_PONT = 4                                   # különböző pont szakaszonként (SAJÁT)
MAX_JELOLT = 30                                # legfeljebb ennyi jelölt töréspont-hely (SAJÁT – futásidő)
BOOTSTRAP_B = 200                              # ESL 264. o.
BOOTSTRAP_MIN_ARANY = 0.8                      # SAJÁT (S9a)


def parameterszam(k: int, nb: int) -> int:
    """K = 1 + k + 3·n_b + 1 (lásd a modul leírását)."""
    return 1 + k + 3 * nb + 1


def megengedett_toresszamok(n: int, k: int, max_tores: int = 2) -> List[int]:
    """A választhatósági kapun (n ≥ 2K) átjutó töréspontszámok."""
    return [nb for nb in range(1, max_tores + 1) if n >= 2 * parameterszam(k, nb)]


def _terv(lnX, lnvc, tau):
    cols = [np.ones(len(lnvc)), *lnX.T] + [np.maximum(0.0, lnvc - t) for t in tau]
    return np.column_stack(cols)


def _wls(X, y, w):
    Wx = X * w[:, None]
    try:
        inv = np.linalg.inv(X.T @ Wx)
    except np.linalg.LinAlgError:
        return None
    beta = inv @ (Wx.T @ y)
    e = y - X @ beta
    return beta, e, inv


def _jelolt_toresek(lnvc, nb, azon=None) -> List[Tuple[float, ...]]:
    """Töréspont-elhelyezések: a különböző vc-k felezőpontjai, szakaszonként legalább MIN_PONT KÜLÖNBÖZŐ ponttal
    (azon: az eredeti pontok sorszáma – bootstrap-mintán egy pont több példánya egy pontnak számít)."""
    azon = np.arange(len(lnvc)) if azon is None else np.asarray(azon)
    u = np.unique(lnvc)
    kozep = (u[:-1] + u[1:]) / 2.0
    if len(kozep) > MAX_JELOLT:          # sok pontnál a töréspont-rács ritkítva
        kozep = kozep[np.unique(np.round(np.linspace(0, len(kozep) - 1, MAX_JELOLT)).astype(int))]
    ki = []
    for tau in combinations(kozep, nb):
        hat = (-np.inf, *tau, np.inf)
        if all(len(np.unique(azon[(lnvc > hat[i]) & (lnvc <= hat[i + 1])])) >= MIN_PONT for i in range(nb + 1)):
            ki.append(tuple(tau))
    return ki


def _aicc(sse_w, n, K):
    """AICc (Burnham–Anderson 2004, 269–270. o.), σ̂² = SSE_w/n; n − K − 1 ≤ 0 → +∞."""
    if n - K - 1 <= 0 or sse_w <= 0:
        return np.inf
    return n * np.log(sse_w / n) + 2 * K + 2 * K * (K + 1) / (n - K - 1)


def _legjobb(lnT, lnX, lnvc, w, nb, azon=None):
    """A legkisebb súlyozott négyzetösszegű töréspont-elhelyezés nb törésponttal: (tau, beta, e, inv) vagy None."""
    best = None
    for tau in _jelolt_toresek(lnvc, nb, azon):
        r = _wls(_terv(lnX, lnvc, tau), lnT, w)
        if r is None:
            continue
        sse = float(np.sum(w * r[1] ** 2))
        if best is None or sse < best[0]:
            best = (sse, tau, *r)
    return None if best is None else best[1:]


def _eljaras(lnT, lnX, lnvc, w, toresszamok, azon=None):
    """A teljes szakaszos eljárás: minden megengedett töréspontszámra a legjobb elhelyezés, közülük az AICc szerinti.
    Visszaad: (nb, tau, beta, e, inv) vagy None."""
    n, k = lnX.shape
    legjobb = None
    for nb in toresszamok:
        r = _legjobb(lnT, lnX, lnvc, w, nb, azon)
        if r is None:
            continue
        tau, beta, e, inv = r
        a = _aicc(float(np.sum(w * e ** 2)), n, parameterszam(k, nb))
        if legjobb is None or a < legjobb[0]:
            legjobb = (a, nb, tau, beta, e, inv)
    return None if legjobb is None else legjobb[1:]


class SzakaszosTaylor(EltartamModell):
    tipus = "szakaszos Taylor (pontokból)"

    def __init__(self, nevek: Sequence[str], tau, beta, inv, s, df, n_pont, boot=None, boot_arany=None, fo: str = "vc",
                 egyseg: str = "m/min"):
        super().__init__(tuple(nevek))
        self.fo, self.egyseg = fo, egyseg            # a töréspontok változója (D4: a fő változó; alapból vc)
        self.tau = tuple(float(t) for t in tau)
        self.b0 = float(beta[0])
        self.b = dict(zip(nevek, map(float, beta[1:1 + len(nevek)])))
        self.c = tuple(float(c) for c in beta[1 + len(nevek):])
        self._inv, self.s, self.df, self.n_pont = inv, s, df, n_pont
        self._boot = boot                           # (b0 (B,), b (B, k), tau (B, 2), c (B, 2)) vagy None
        self.boot_arany = boot_arany                # a sikeres bootstrap-minták aránya
        self.log_konvex = False
        # javaslat 8 (2026-11-12): ha minden töréspontnál a meredekség tovább csökken (c_j ≤ 0), ln T a változók
        # logaritmusában KONKÁV darabonként lineáris, azaz a szakaszok egyeneseinek MINIMUMA: T = min_j T_j, T_j monom.
        # Ekkor 1/T = max_j 1/T_j, a költség és az idő általánosított posinom → a feladat log-változókban konvex (Boyd et al.
        # 2007, 84–86. o.: posinomok maximuma; 103. o.), az egzakt megoldó a globális optimumot adja. c_j > 0 esetén
        # (a szakaszok maximuma) ez nem igaz → GA, PSO, cellás rács.
        self.log_konkav = all(c <= 0 for c in self.c)
        self.leiras = ("szakaszos Taylor, " + f"{n_pont} pontból, {len(self.tau) + 1} szakasz: "
                       + "; ".join(f"{h} m = {m:.3f}" for h, m in self.szakaszok())).replace(".", ",")

    def szakaszok(self) -> List[Tuple[str, float]]:
        """[(felirat, m)] szakaszonként – m = −1/(a fő változó szerinti meredekség a szakaszban)."""
        hat = [None, *[float(np.exp(t)) for t in self.tau], None]
        ki, meredek = [], self.b[self.fo]
        fo, egys = self.fo, (" " + self.egyseg if self.egyseg else "")
        for i in range(len(self.tau) + 1):
            if i:
                meredek += self.c[i - 1]
            lo, hi = hat[i], hat[i + 1]
            sz = (lambda x: f"{x:.0f}") if fo == "vc" else (lambda x: f"{x:.4g}")       # vc: a korábbi alak
            felirat = (f"{fo} < {sz(hi)}" if lo is None else f"{fo} > {sz(lo)}" if hi is None else f"{sz(lo)}–{sz(hi)}")
            ki.append((felirat + egys + ":", -1.0 / meredek if meredek < 0 else float("inf")))
        return ki

    def darabok(self) -> List[Tuple[float, Dict[str, float]]]:
        """A szakaszok egyenesei teljes tartományra kiterjesztve: [(b0_j, {név: b_j})], ln T_j = b0_j + Σ b_j·ln v.
        A j-edik szakaszban az első j töréspont tagja aktív: c_i·(ln vc − τ_i). Konkáv modellnél ln T = min_j ln T_j."""
        ki = []
        for j in range(len(self.tau) + 1):
            b0 = self.b0 - sum(self.c[i] * self.tau[i] for i in range(j))
            b = dict(self.b)
            b[self.fo] = self.b[self.fo] + sum(self.c[:j])
            ki.append((b0, b))
        return ki

    def meredeksegek(self):
        m, ki = self.b[self.fo], [self.b[self.fo]]
        for c in self.c:
            m += c
            ki.append(m)
        return ki

    def _x(self, v):
        alak = np.broadcast(*[np.asarray(v[k], float) for k in self.b]).shape
        lnvc = np.broadcast_to(np.log(np.asarray(v[self.fo], float)), alak)
        cols = [np.ones(alak)] + [np.broadcast_to(np.log(np.asarray(v[k], float)), alak) for k in self.b] + \
               [np.maximum(0.0, lnvc - t) for t in self.tau]
        return np.stack(cols, axis=-1)

    def lnT(self, v):
        x = self._x(v)
        return x @ np.array([self.b0, *self.b.values(), *self.c])

    def lnT_szoras(self, v):
        if self.s is None:
            return None
        if self._boot is None:                      # tartalék: a töréspontokat ismertnek vevő zárt képlet
            x = self._x(v)
            q = np.einsum("...i,ij,...j->...", x, self._inv, x)
            return self.s * np.sqrt(1.0 + q)
        b0, B, tau, c = self._boot
        alak = np.broadcast(*[np.asarray(v[k], float) for k in self.b]).shape
        L = np.stack([np.broadcast_to(np.log(np.asarray(v[k], float)), alak).ravel() for k in self.b], axis=-1)  # (N, k)
        lnvc = L[:, list(self.b).index(self.fo)]
        pred = b0[:, None] + B @ L.T + np.sum(c[:, None, :] * np.maximum(0.0, lnvc[None, :, None] - tau[:, None, :]), axis=-1)
        var = np.var(pred, axis=0, ddof=1)
        return np.sqrt(var + self.s ** 2).reshape(alak)


def illeszt(lnT, lnX: np.ndarray, nevek: Sequence[str], suly=None, max_tores: int = 2, loo: bool = True,
            bootstrap: int = BOOTSTRAP_B, seed: int = 0, fo: str = "vc", egyseg: Optional[str] = None):
    """Szakaszos Taylor illesztése a fő változó (alapból vc – D4) mentén. Visszaad: (modell, LOO-maradékok vagy None, K)
    vagy None, ha egyik töréspontszám sem jut át a kapun, vagy nincs elég különböző pont (szakaszonként MIN_PONT)."""
    nevek = list(nevek)
    if fo not in nevek:
        return None
    n, k = lnX.shape
    w = np.ones(n) if suly is None else np.asarray(suly, float)
    lnvc = lnX[:, nevek.index(fo)]
    szamok = megengedett_toresszamok(n, k, max_tores)
    r = _eljaras(lnT, lnX, lnvc, w, szamok)
    if r is None:
        return None
    nb, tau, beta, e, inv = r
    K = parameterszam(k, nb)
    M = K - 1                                          # effektív paraméterszám a σ² nélkül (ESL 325. o.)
    s = float(np.sqrt(np.sum(w * e ** 2) / (n - M))) if n > M else None
    # bootstrap (ESL 261–264. o.): a teljes eljárás minden mintán; a kapu az eredeti pontszámmal
    boot, arany = None, None
    if bootstrap and s is not None:
        rng = np.random.default_rng(seed)
        b0s, Bs, taus, cs = [], [], [], []
        for _ in range(bootstrap):
            idx = rng.integers(0, n, n)
            rb = _eljaras(lnT[idx], lnX[idx], lnvc[idx], w[idx], szamok, azon=idx)
            if rb is None:
                continue
            nbb, tb, bb = rb[0], rb[1], rb[2]
            b0s.append(bb[0]); Bs.append(bb[1:1 + k])
            taus.append(list(tb) + [0.0] * (max_tores - nbb)); cs.append(list(bb[1 + k:]) + [0.0] * (max_tores - nbb))
        arany = len(b0s) / bootstrap
        if len(b0s) >= 2:
            boot = (np.array(b0s), np.array(Bs), np.array(taus), np.array(cs))
    mod = SzakaszosTaylor(nevek, tau, beta, inv, s, n - M, n, boot, arany, fo=fo,
                          egyseg=("m/min" if fo == "vc" else "") if egyseg is None else egyseg)
    if not loo:
        return mod, None, K
    # méltányos LOO: minden hajtásban a teljes eljárás (töréspont helye és száma) újra – ESL 246. o.
    maradek = np.full(n, np.nan)
    for i in range(n):
        m = np.arange(n) != i
        ri = _eljaras(lnT[m], lnX[m], lnvc[m], w[m], szamok)
        if ri is None:
            continue
        x = _terv(lnX[i:i + 1], lnvc[i:i + 1], ri[1])
        maradek[i] = lnT[i] - float((x @ ri[2])[0])
    return mod, maradek, K
