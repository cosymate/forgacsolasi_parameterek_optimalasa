"""Modellalkotás a pontokból és modellválasztás (D-terv D.5) – az MI egyik fele.

Jelöltek (mind ln T-re, a változók logaritmusában, csak az AZONOSÍTHATÓ – a pontokban változó – változókkal) és a K
paraméterszám (a σ²-tel együtt – Burnham–Anderson 2004, 269. o.; CLAUDE.md X1, X2c, Y1, 2026-11-17):
    1. log-lineáris (Taylor-család)          K = 1 + k + 1
    1b. szakaszos Taylor (vc mentén 1–2 töréspont)  K = 1 + k + 3·n_b + 1 (lásd szakaszos.py; ESL 325. o.)
    2. Colding (he-vel)                      K = 5 + 1
    3. Gauss-folyamat (Taylor-trend + GP)    nemparaméteres; hatásos paraméterszám (1 + k) + k + 2 (a kapuhoz)
    4. RBF-interpoláció                      mint a GP (választható jelölt, bizonytalanság nélkül)
Választhatósági kapu: n ≥ 2·K (SAJÁT – sajat_dontesek_jegyzet S3); a log-lineáris tartalékként n ≥ 1 + k pontnál is.
Mérce: kihagyásos (LOO) hiba ln T-ben, SÚLYOZOTT: MSE_w = Σw·e²/Σw, standard hibája s_w/√n_eff, s_w² = Σw(e² − MSE_w)²/
(Σw − Σw²/Σw), n_eff = (Σw)²/Σw² (SAJÁT – S6; minden súly 1 esetén a súlyozatlan std(e²)/√n). A kijelzett medián és átlagos %
eltérés súlyozatlan (Cukor–Jurković 2010, 6. o., (7) – S7).
EGY-STANDARD-HIBA SZABÁLY (ESL, Hastie–Tibshirani–Friedman 2009, 244. o.): a legkisebb hibájú jelölt hibája + egy standard hiba
határon belül a LEGTAKARÉKOSABB jelölt nyer – a paraméteres jelöltek K szerint (egyenlőségnél: log-lineáris → szakaszos →
Colding), a nemparaméteres GP és RBF utánuk (SAJÁT – S5). LOO-nál a hajtás egy pont, így a pontonkénti SE a hajtásonkénti
(ESL 242. o.: K = N). A felhasználó felülbírálhatja (`kenyszeritett`).
Érvényességi tartomány: doboz (változónként a pontok min–max-a) és a pontok log-térbeli konvex burka (B2; ≥ k + 2 pont).
FŐ VÁLTOZÓ (D4, CLAUDE.md „V-2 DÖNTÉS”, 2026-11-19; S58): a szakaszos modell töréspontjai, az U1-es „éltartam nő a
sebességgel” figyelmeztetés, a görbültségi próba, a Colding-modell sebesség-változója és a szimbolikus hihetőség a fő
változó mentén fut – a kijelölt döntési változó, különben a „vc”, különben az első döntési változó (`eltartam.fo_valtozo`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..eltartam.modell import ColdingEltartam, EltartamModell, fo_valtozo as fo_valtozo_fel
from ..eltartam.pontok import azonosithatosag, ellenoriz, forras_cimke, forras_felirat, hasznalt, kitolt
from . import loglinearis, szakaszos
from .gp import GPModell
from .rbf import RBFModell

SORREND = ("loglin", "szakaszos", "colding", "gp", "rbf")      # családsorrend (egyenlő K-nál, és a GP, RBF a végén)
NEMPARAMETERES = ("gp", "rbf")
COLDING_K = 6                                                  # 5 állandó + σ²


def suly_mse(e, w=None):
    """Súlyozott MSE és standard hibája (S6): (MSE_w, SE) a véges maradékokon; w = None → minden súly 1."""
    e = np.asarray(e, float)
    w = np.ones(len(e)) if w is None else np.asarray(w, float)
    jo = np.isfinite(e)
    e, w = e[jo], w[jo]
    if not len(e) or w.sum() <= 0:
        return np.nan, np.nan
    sw, sw2 = w.sum(), np.sum(w ** 2)
    mse = float(np.sum(w * e ** 2) / sw)
    nevezo = sw - sw2 / sw
    if len(e) < 2 or nevezo <= 0:
        return mse, np.nan
    s2 = float(np.sum(w * (e ** 2 - mse) ** 2) / nevezo)
    return mse, float(np.sqrt(s2) / np.sqrt(sw ** 2 / sw2))


def hajtas_mse(e, w, hajtas):
    """K-szoros CV (szimbolikus mód): MSE_w a teljes súlyozott átlag, a standard hiba a hajtásonkénti MSE_w-k szórásából
    (ESL 244. o.: „the standard errors of the individual … error rates for each of the … parts”) – CLAUDE.md X2b."""
    e = np.asarray(e, float)
    w = np.ones(len(e)) if w is None else np.asarray(w, float)
    mse, _ = suly_mse(e, w)
    reszek = []
    for f in np.unique(hajtas):
        m = (hajtas == f) & np.isfinite(e)
        if m.any() and w[m].sum() > 0:
            reszek.append(float(np.sum(w[m] * e[m] ** 2) / w[m].sum()))
    se = float(np.std(reszek, ddof=1) / np.sqrt(len(reszek))) if len(reszek) > 1 else np.nan
    return mse, se


def takarekossagi_kulcs(j) -> tuple:
    """Az egy-SE szabály sorrendje (S5): paraméteresek K szerint (egyenlőségnél családsorrend), utánuk a GP és az RBF."""
    return (j.kod in NEMPARAMETERES, j.n_param if j.kod not in NEMPARAMETERES else 0, SORREND.index(j.kod))
NEV = {"loglin": "log-lineáris (Taylor-család)", "szakaszos": "szakaszos Taylor", "colding": "Colding",
       "gp": "Gauss-folyamat (hibrid)", "rbf": "RBF-interpoláció", "szimbolikus": "szimbolikus regresszió"}


@dataclass
class Jelolt:
    kod: str
    modell: Optional[EltartamModell]
    loo: Optional[np.ndarray] = None
    n_param: int = 0
    valaszthato: bool = False
    ok: str = ""                                   # miért nem választható / miért nem illeszthető
    suly: Optional[np.ndarray] = None              # a pontok súlya (a mérce súlyozott – S6)
    hajtas: Optional[np.ndarray] = None            # K-szoros CV-nél a hajtások (az SE a hajtásokból – X2b)

    @property
    def nev(self):
        return NEV[self.kod]

    def stat(self):
        e = self.loo[np.isfinite(self.loo)] if self.loo is not None else np.array([])
        if not len(e):
            return {"loo_rmse": np.nan, "loo_median_pct": np.nan, "loo_atlag_pct": np.nan, "loo_mse": np.nan,
                    "loo_mse_se": np.nan,
                    "nem_josolhato": 0 if self.loo is None else int(np.sum(~np.isfinite(self.loo)))}
        # relatív hiba pontonként |T_mért − T_jósolt| / T_mért = |1 − T_jósolt/T_mért| (e = ln T_mért − ln T_jósolt);
        # medián (mint a B3-ban) és ÁTLAGOS SZÁZALÉKOS ELTÉRÉS (Cukor–Jurković 2010, 6. o., (7) egyenlet – a műszaki
        # olvasónak érthetőbb, mint az ln T-beli RMSE) [javaslat 2, 2026-11-12] – SÚLYOZATLAN, leíró adat (S7)
        rel = np.abs(np.expm1(-e))
        # a választás mércéje SÚLYOZOTT (S6); K-szoros CV-nél az SE a hajtásonkénti hibákból (X2b)
        mse, se = (hajtas_mse(self.loo, self.suly, self.hajtas) if self.hajtas is not None
                   else suly_mse(self.loo, self.suly))
        return {"loo_rmse": float(np.sqrt(mse)), "loo_median_pct": float(100 * np.median(rel)),
                "loo_atlag_pct": float(100 * np.mean(rel)), "loo_mse": mse, "loo_mse_se": se,
                "nem_josolhato": int(np.sum(~np.isfinite(self.loo)))}


@dataclass
class ModellEredmeny:
    modell: EltartamModell
    valasztott: str
    jeloltek: List[Jelolt]
    valtozok: List[str]
    allando: Dict[str, float]
    tabla: pd.DataFrame
    uzenetek: List[str] = field(default_factory=list)
    szimbolikus: Optional[Dict] = None             # szimbolikus módban: a képlet, a hibagörbe és a jelölt képletek
    fo_valtozo: str = "vc"                         # D4: a fő (sebesség jellegű) változó

    def osszefoglalo(self) -> pd.DataFrame:
        return pd.DataFrame([{"jelölt": j.nev, "paraméter": j.n_param, "választható": j.valaszthato,
                              "választott": j.kod == self.valasztott, **j.stat(), "megjegyzés": j.ok}
                             for j in self.jeloltek])


def _burok_es_doboz(modell: EltartamModell, V: Dict[str, np.ndarray], uzenet: List[str]):
    from ..modellek import Burok
    modell.doboz = {k: (float(np.min(x)), float(np.max(x))) for k, x in V.items()}
    # S47 (indoklás 2026-11-24): k + 1 pont a nem elfajult burok minimuma (két változónál háromszög); a +1, hogy a
    # log-lineáris modell (k + 1 állandó) hibája becsülhető legyen: σ̂² = Σ(y − ŷ)²/(N − p − 1), N − p − 1 > 0
    # (Hastie et al., 2009, 47. o.). A k itt a pontokban VÁLTOZÓ tengelyek száma: a V a modell azonosítható változóit
    # (ill. a Colding-nál a he-t és a fő változót) tartalmazza – az állandó tengelyt a hívó már kihagyta.
    k = len(V)
    if len(next(iter(V.values()))) >= k + 2 and k >= 1:
        try:
            modell.burok = Burok.pontokbol(**V)
        except Exception:                                  # pl. egy síkba eső pontok
            modell.burok = None
            uzenet.append("A pontok konvex burka nem állítható elő (a pontok egy alacsonyabb dimenziós síkban vannak) – "
                          "érvényességi tartományként csak a doboz.")
    else:
        uzenet.append("Kevés pont a konvex burokhoz – érvényességi tartományként csak a doboz.")


MODOK = ("alap", "szimbolikus")
SZ_STABILITAS = 5          # szimbolikus módban ennyi seeddel fut az összes ponton futó keresés (javaslat 3)


def modellt_epit(tabla: pd.DataFrame, muveletelem, geometria: Dict, szerszam=None,
                 jeloltek: Sequence[str] = SORREND, kenyszeritett: Optional[str] = None,
                 suly: bool = True, seed: int = 0, mod: str = "alap",
                 fo_valtozo: Optional[str] = None) -> ModellEredmeny:
    """A ponttáblából éltartam-modell. ValueError érthető üzenettel, ha a pontokból nem építhető modell.
    mod = "alap": ismert alakú jelöltek + LOO-választás; "szimbolikus": szabad szimbolikus regresszió (SZ-TERV).
    fo_valtozo: a felhasználó által kijelölt fő változó (D4); None → „vc”, ha van, különben az első döntési változó."""
    if mod not in MODOK:
        raise ValueError(f"Ismeretlen modellalkotási mód: {mod!r} (alap, szimbolikus).")
    fo, fo_uz = fo_valtozo_fel([v.nev for v in muveletelem.valtozok], fo_valtozo)
    t, uzenet, jo, allando, n, lnT, lnX, V = _elokeszit(tabla, muveletelem, geometria, fo)
    if fo_uz:
        uzenet.insert(0, fo_uz)
    w = t["suly"].to_numpy(float) if suly and "suly" in t else None
    ce = colding_engedett(fo, fo_valtozo)
    if mod == "szimbolikus":
        me = _szimbolikus_epit(t, uzenet, jo, allando, n, lnT, lnX, V, w, muveletelem, geometria, szerszam, seed, fo,
                               ce)
    else:
        g = muveletelem.geometria(geometria)
        ered: List[Jelolt] = []
        p = 1 + len(jo)
        me = _alap_epit(t, uzenet, jo, allando, n, lnT, lnX, V, w, ered, p, muveletelem, g, szerszam, jeloltek,
                        kenyszeritett, seed, fo, ce)
    me.fo_valtozo = fo
    return me


# D6 (CLAUDE.md, 2026-11-24; S58 kiegészítés): a Colding-összefüggés a forgácsolási sebességet adja meg (dolgozat 2.3,
# Johansson 2019, 37. o.) – a sebesség szerepe rögzített. Ezért csak akkor jelölt, ha a fő változót a felhasználó kijelölte,
# vagy a fő változó „vc” nevű; tartalékként választott első változóval (pl. f) az illesztés nem konvergálna.
COLDING_FO_UZENET = "A Colding-összefüggés nem jelölt: jelölje ki a sebesség jellegű fő változót."


def colding_engedett(fo: str, kijelolt: Optional[str]) -> bool:
    return kijelolt is not None or fo == "vc"


def _fo_egyseg(muveletelem, fo) -> str:
    if fo == "vc":                                  # a korábbi szövegek változatlanok maradnak
        return "m/min"
    return next((v.egyseg for v in muveletelem.valtozok if v.nev == fo), "") or ""


def _elokeszit(tabla, muveletelem, geometria, fo="vc"):
    """Közös előkészítés: kitöltés, ellenőrzés, azonosíthatóság, ln-értékek. ValueError, ha nem építhető modell."""
    valt = list(muveletelem.eltartam_valtozok)
    g = muveletelem.geometria(geometria)
    t, uzenet = kitolt(hasznalt(tabla), valt, g)
    hibak = [h for h in ellenoriz(t, valt) if "ismétlés" not in h]
    uzenet += [h for h in ellenoriz(t, valt) if "ismétlés" in h]
    if hibak:
        raise ValueError(" ".join(hibak))
    jo, allando, _ = azonosithatosag(t, valt)
    if fo is None or fo not in jo:
        if fo == "vc":
            raise ValueError("A pontokban a vágósebesség nem változik – legalább két különböző vc-jű pont kell "
                             "(pl. katalógusérték éltartam-korrekcióval vagy két üzemi beállítás).")
        raise ValueError(f"A pontokban a(z) {fo} (fő változó) nem változik – legalább két különböző {fo}-értékű pont "
                         "kell; vagy jelölj ki másik fő változót az 1. lépésben.")
    for k, v in allando.items():
        dv = next((x for x in muveletelem.valtozok if x.nev == k), None)
        ertek = f"{v:g}".replace(".", ",")
        if dv is not None:
            uzenet.append(f"{dv.cimke.split(' ')[0]} hatására nincs adat – {k} rögzítve {ertek} {dv.egyseg} értéken. "
                          f"Adjon meg legalább egy pontot más {k}-értékkel.")
        else:
            uzenet.append(f"A(z) {k} a pontokban állandó ({ertek}) – a modellben nem szerepel; a feladat {k}-értékének "
                          "ettől eltérő hatása nem becsülhető.")
    n = len(t)
    lnT = np.log(t["T"].to_numpy(float))
    if n >= 2 and np.ptp(lnT) < 1e-9:
        # minden pont ugyanarra az éltartamra szól (pl. csak 15 perces katalógusértékek) → T(vc) nem becsülhető
        ertek = f"{float(np.exp(lnT[0])):g}".replace(".", ",")
        raise ValueError(f"Mind a(z) {n} pont ugyanarra az éltartamra ({ertek} perc) vonatkozik, ezért az éltartam "
                         "sebességfüggése ebből nem becsülhető. Adj meg más éltartamú pontot (üzemi darab/él, mérés), vagy "
                         "kapcsold be a katalógus-segédben az éltartam-kiterjesztést (feltevés).")
    lnX = np.column_stack([np.log(t[k].to_numpy(float)) for k in jo])
    V = {k: t[k].to_numpy(float) for k in jo}
    uzenet += szuk_tartomany_uzenetek(V, t["T"].to_numpy(float), muveletelem)
    return t, uzenet, jo, allando, n, lnT, lnX, V


# ---------------------------------------------------------------------- adatterjedelem-diagnosztika (javaslat 9)
# Johansson et al. (2018, 200. o.): a mérési pontokat úgy kell választani, hogy a vágósebesség, az egyenértékű
# forgácsvastagság és az éltartam tartománya a lehető legnagyobb legyen. A küszöb SAJÁT DÖNTÉS (a forrás nem ad számot):
# ln(max/min) < 0,3 (max/min < 1,35) esetén a változó hatása a zajhoz képest kis tartományból becsülhető csak.
SZUK_LOG = 0.3


def szuk_tartomanyok(V: Dict[str, np.ndarray]) -> Dict[str, tuple]:
    """A pontokban változó, de szűk tartományú mennyiségek: {név: (min, max)} (ln(max/min) < SZUK_LOG)."""
    ki = {}
    for k, x in V.items():
        x = np.asarray(x, float)
        x = x[np.isfinite(x) & (x > 0)]
        if len(x) >= 2 and 1e-9 < np.ptp(np.log(x)) < SZUK_LOG:
            ki[k] = (float(np.min(x)), float(np.max(x)))
    return ki


def szuk_tartomany_uzenetek(V: Dict[str, np.ndarray], T: np.ndarray, muveletelem=None) -> List[str]:
    sz = lambda v: f"{v:.3g}".replace(".", ",")
    egys = {v.nev: v.egyseg for v in getattr(muveletelem, "valtozok", [])}
    ki = []
    for k, (lo, hi) in szuk_tartomanyok(V).items():
        ki.append(f"A(z) {k} mért tartománya szűk ({sz(lo)}–{sz(hi)} {egys.get(k, '')}, max/min = {sz(hi / lo)}) – "
                  f"a hatása ebből nem becsülhető megbízhatóan; a következő próbánál érdemes a(z) {k} értékét ezen a "
                  "tartományon kívül választani (Részletek → javasolt következő próba).".replace("  ", " "))
    tt = szuk_tartomanyok({"T": T})
    if tt:
        lo, hi = tt["T"]
        ki.append(f"Az éltartamok tartománya szűk ({sz(lo)}–{sz(hi)} min, max/min = {sz(hi / lo)}) – az éltartam "
                  "sebességfüggésének becslése bizonytalan; érdemes rövidebb és hosszabb éltartamú pontot is felvenni.")
    return ki


def _alap_epit(t, uzenet, jo, allando, n, lnT, lnX, V, w, ered, p, muveletelem, g, szerszam, jeloltek, kenyszeritett,
               seed, fo="vc", colding_ok=True):
    # 1. log-lineáris: K = p + 1 (σ²); kapu n ≥ 2K, tartalékként n ≥ p (az együtthatók száma)
    K_ll = p + 1
    if n >= p:
        mod, loo = loglinearis.illeszt(lnT, lnX, jo, w)
        j = Jelolt("loglin", mod, loo, K_ll, True, suly=w)
        if n < 2 * K_ll:
            j.ok = f"kevés pont ({n} < 2·{K_ll}) – tartalékként választható"
        ered.append(j)
    else:
        ered.append(Jelolt("loglin", None, None, K_ll, False, f"legalább {p} pont kell"))

    # 1b. szakaszos Taylor (R2): töréspontok a fő változó (alapból vc – D4) mentén
    if "szakaszos" in jeloltek:
        ered.append(_szakaszos_jelolt(lnT, lnX, jo, w, n, seed, fo, _fo_egyseg(muveletelem, fo)))
    # 2. Colding (he-vel; a sebesség-változó a fő változó)
    if "colding" in jeloltek:
        cj = _colding_jelolt(t, muveletelem, szerszam, w, g, fo, colding_ok)
        ered.append(cj)
        if cj.ok == COLDING_FO_UZENET:
            uzenet.append(COLDING_FO_UZENET)
    # 3. GP, 4. RBF
    peff = (1 + len(jo)) + len(jo) + 2
    for kod, osztaly in (("gp", GPModell), ("rbf", RBFModell)):
        if kod not in jeloltek:
            continue
        if n < max(2 * peff, len(jo) + 3):
            ered.append(Jelolt(kod, None, None, peff, False, f"legalább {max(2 * peff, len(jo) + 3)} pont kell"))
            continue
        try:
            mod = osztaly(lnT, lnX, jo, w, seed=seed) if kod == "gp" else osztaly(lnT, lnX, jo)
            ered.append(Jelolt(kod, mod, mod.loo(), peff, True, suly=w))
        except Exception as hiba:
            ered.append(Jelolt(kod, None, None, peff, False, f"nem illeszthető ({hiba})"))

    # választás: egy-standard-hiba szabály
    valaszthatok = [j for j in ered if j.valaszthato and j.modell is not None]
    if not valaszthatok:
        raise ValueError(f"Kevés pont a modellalkotáshoz: a pontokban {len(jo)} mennyiség változik ({', '.join(jo)}), "
                         f"ehhez legalább {p} pont kell (most {n}). Adj meg még pontot, vagy olyan pontokat, amelyekben "
                         + ("csak a vágósebesség változik." if fo == "vc" else f"csak a(z) {fo} változik."))
    if kenyszeritett:
        val = next((j for j in ered if j.kod == kenyszeritett and j.modell is not None), None)
        if val is None:
            raise ValueError(f"A kért modell ({NEV.get(kenyszeritett, kenyszeritett)}) nem illeszthető ezekre a pontokra.")
        uzenet.append(f"A modellt a felhasználó választotta: {val.nev}.")
    else:
        stat = {j.kod: j.stat() for j in valaszthatok}
        veges = [j for j in valaszthatok if np.isfinite(stat[j.kod]["loo_mse"])]
        if not veges:
            # pl. annyi pont, ahány paraméter: a modell pontosan átmegy rajtuk, a kihagyásos hiba nem számolható
            val = next(j for j in valaszthatok if j.kod == "loglin") if any(j.kod == "loglin" for j in valaszthatok) \
                else valaszthatok[0]
            uzenet.append(f"A pontok száma ({n}) nem nagyobb a modell paramétereinél ({val.n_param}): a modell pontosan "
                          "átmegy a pontokon, a hibája nem becsülhető. Adj meg még legalább egy pontot.")
        else:
            legjobb = min(veges, key=lambda j: stat[j.kod]["loo_mse"])
            se = stat[legjobb.kod]["loo_mse_se"]
            hatar = stat[legjobb.kod]["loo_mse"] + (se if np.isfinite(se) else 0)
            val = next((j for j in sorted(veges, key=takarekossagi_kulcs) if stat[j.kod]["loo_mse"] <= hatar), legjobb)
    uzenet += _magyarazat(ered, val, kenyszeritett, muveletelem, lnT, lnX, jo, w, t, fo)
    modell = val.modell
    Vm = V if val.kod != "colding" else {"he": t["he"].to_numpy(float), fo: t[fo].to_numpy(float)}
    try:                                         # U1: éltartam nő-e a fő változóval (csak figyelmeztetés)
        uzenet += sebesseg_hihetoseg(val, Vm, lnT, lnX, jo, w, t, fo, _fo_egyseg(muveletelem, fo))
    except Exception:                            # az ellenőrzés hibája ne akadályozza a modellalkotást
        pass
    _burok_es_doboz(modell, Vm, uzenet)

    # pontonkénti eredmények a táblában
    t = t.copy()
    t["loo_maradek_lnT"] = val.loo
    t["loo_pct"] = 100 * np.expm1(-val.loo) if val.loo is not None else np.nan       # jósolt/mért − 1
    if modell.burok is not None:
        t["burkon_belul"] = modell.burok.tavolsag(**{k: Vm[k] for k in modell.burok.tengelyek}) <= 1e-9
    _forras_szint(t, uzenet, val.loo is not None)
    modell.n_pont = n
    modell.forras = _forras_osszegzes(t)
    return ModellEredmeny(modell, val.kod, ered, jo, allando, t, uzenet)


def _forras_osszegzes(t) -> str:
    """A pontok forráscímkéi darabszámmal (D5: a régi kódok magyar felirattal, az üres címke „címke nélkül”)."""
    if "forras" not in t:
        return ""
    f = t["forras"].map(lambda c: forras_felirat(c) or "címke nélkül")
    return ", ".join(f"{k}: {v}" for k, v in f.value_counts().items())


def _forras_szint(t, uzenet, van_maradek=True):
    """Forráscsoportok szinteltérése (D.12/3/6; S26): a kihagyásos maradékok forráscímke szerinti átlaga. D5 (S60): a
    csoport a szabad forráscímke; csak legalább két különböző, NEM ÜRES címke esetén fut, az üres címkéjű pontok nem
    alkotnak csoportot. A jelzés a címkéket nevezi meg (a régi kódok magyar felirattal)."""
    if "forras" not in t or not van_maradek:
        return
    cimke = t["forras"].map(forras_cimke)
    nem_ures = cimke[cimke != ""]
    if nem_ures.nunique() < 2:
        return
    cimkek = sorted(nem_ures.unique(), key=lambda c: forras_felirat(c))
    for fr in cimkek:
        e = t.loc[cimke == fr, "loo_maradek_lnT"].to_numpy(float)
        e = e[np.isfinite(e)]
        if len(e) and abs(np.expm1(np.mean(e))) > 0.15:
            tobbi = ", ".join(f"„{forras_felirat(c)}”" for c in cimkek if c != fr)
            szazalek = f"{100 * np.expm1(np.mean(e)):+.0f}"
            uzenet.append(f"A(z) „{forras_felirat(fr)}” címkéjű pontok szintje {szazalek}%-kal eltér a modelltől (a többi "
                          f"címke: {tobbi}) – lehet, hogy más lapkára vagy körülményre vonatkoznak; javaslat: a címke "
                          "szerinti súlyozás (Súly oszlop) vagy csak a saját pontok.")


# ---------------------------------------------------------------------- szimbolikus regresszió (SZ-TERV)
def _hajtas_maradek(epit, hajtas, n):
    """Kereszt-validált maradékok ugyanazokkal a hajtásokkal: epit(tan, ki) → a kihagyott pontok jósolt ln T-je (vagy
    None, ha a jelölt a betanító részen nem illeszthető)."""
    e = np.full(n, np.nan)
    for f in np.unique(hajtas):
        tan, ki = np.where(hajtas != f)[0], np.where(hajtas == f)[0]
        try:
            p = epit(tan, ki)
        except Exception:
            p = None
        if p is not None:
            e[ki] = p
    return e


def _alap_osszevetes(t, lnT, lnX, jo, w, hajtas, muveletelem, g, szerszam, seed, fo="vc",
                     colding_ok=True) -> List[Jelolt]:
    """Az alapmód jelöltjei UGYANAZOKKAL a hajtásokkal kereszt-validálva (méltányos összevetés a szimbolikus
    képlettel – SZ-TERV 3. fenntartás). Csak összevetés: a szimbolikus módban nem ezek közül választunk."""
    n = len(lnT)
    ww = np.ones(n) if w is None else w
    v_of = lambda idx: {k: np.exp(lnX[idx, i]) for i, k in enumerate(jo)}
    ki = []

    def loglin(tan, kk):
        mod, _ = loglinearis.illeszt(lnT[tan], lnX[tan], jo, ww[tan])
        return lnT[kk] - np.asarray(mod.lnT(v_of(kk)), float)
    ki.append(Jelolt("loglin", None, _hajtas_maradek(loglin, hajtas, n), 1 + len(jo) + 1, False, "összevetés (alapmód)"))

    def szak(tan, kk):
        r = szakaszos.illeszt(lnT[tan], lnX[tan], jo, ww[tan], loo=False, bootstrap=0, fo=fo)
        return None if r is None else lnT[kk] - np.asarray(r[0].lnT(v_of(kk)), float)
    e = _hajtas_maradek(szak, hajtas, n)
    if np.isfinite(e).any():
        ki.append(Jelolt("szakaszos", None, e, szakaszos.parameterszam(len(jo), 1), False, "összevetés (alapmód)"))

    peff = (1 + len(jo)) + len(jo) + 2
    if int(0.8 * n) >= max(2 * peff, len(jo) + 3):
        def gp(tan, kk):
            mod = GPModell(lnT[tan], lnX[tan], jo, ww[tan], seed=seed)
            return lnT[kk] - np.asarray(mod.lnT(v_of(kk)), float)
        ki.append(Jelolt("gp", None, _hajtas_maradek(gp, hajtas, n), peff, False, "összevetés (alapmód)"))

    he, _ = _he_pontokra(t, muveletelem, g, szerszam)
    if colding_ok and he is not None and np.all(np.isfinite(he)) and np.all(he > 0) and np.ptp(np.log(he)) > 1e-6:
        from ..illesztes import colding_illesztes_he
        vc, T = t[fo].to_numpy(float), t["T"].to_numpy(float)

        def colding(tan, kk):
            c = colding_illesztes_he(vc[tan], he[tan], T[tan], irany="lnT", gyors=True)
            if c is None:
                return None
            l = ColdingEltartam(c["K"], c["H"], c["M"], c["N0"], c["L"], vnev=fo).lnT({fo: vc[kk], "he": he[kk]})
            return lnT[kk] - np.asarray(l, float)
        ki.append(Jelolt("colding", None, _hajtas_maradek(colding, hajtas, n), COLDING_K, False, "összevetés (alapmód)"))
    for j in ki:
        j.suly, j.hajtas = w, hajtas
        nj = j.stat()["nem_josolhato"]
        if nj:
            j.ok += f"; {nj} pont nem jósolható – a hiba a többin"
    return ki


def alap_legjobb(jeloltek) -> Optional[Jelolt]:
    """Szimbolikus módban az alapmód legjobb összevetett jelöltje: a legkisebb kereszt-validált MSE-jű azok közül,
    amelyek MINDEN pontot jósolni tudnak (a Colding-modell egyes hajtásokban a negatív nevező miatt nem jósol)."""
    alap = [x for x in jeloltek if x.kod != "szimbolikus" and np.isfinite(x.stat()["loo_mse"])
            and x.stat()["nem_josolhato"] == 0]
    return min(alap, key=lambda x: x.stat()["loo_mse"]) if alap else None


def _szimbolikus_epit(t, uzenet, jo, allando, n, lnT, lnX, V, w, muveletelem, geometria, szerszam, seed, fo="vc",
                      colding_ok=True):
    from . import szimbolikus as sz
    if n < sz.SZ_MIN_PONT:
        raise ValueError(f"A szimbolikus regresszióhoz legalább {sz.SZ_MIN_PONT} érvényes pont kell (most {n}): kevesebb "
                         "pontból a képlet alakja nem választható ki megbízhatóan, a keresés a zajra illeszkedne. Adj meg "
                         "több pontot, vagy használd az alapmódot (modellillesztés).")
    r = sz.illeszt(lnT, lnX, jo, w, seed=seed, stabilitas=SZ_STABILITAS, fo=fo)
    szimb = r.modell
    g = muveletelem.geometria(geometria)
    j = Jelolt("szimbolikus", szimb, r.cv_maradek, len(sz._allando_utak(r.fa)) + 2, True, suly=w, hajtas=r.hajtas)
    ered = [j] + _alap_osszevetes(t, lnT, lnX, jo, w, r.hajtas, muveletelem, g, szerszam, seed, fo,
                                 colding_ok)
    hasznalatlan = [k for k in jo if k not in szimb.valtozok]
    if hasznalatlan:
        uzenet.append("A választott képletben nem szerepel: " + ", ".join(hasznalatlan) + " – a pontok alapján ennek "
                      "hatása a többihez képest elhanyagolható (az optimum ebben a változóban a tartomány szélére kerülhet).")

    # Javaslat 1 (2026-11-12): a szimbolikus képlet és a log-lineáris (kiterjesztett Taylor) modell UGYANAZOKON a
    # félretett pontokon; ha a képlet nem ÉRDEMBEN pontosabb (egy-standard-hiba szabály: a log-lineáris hibája a
    # szimbolikusé + egy standard hibán belül van), a log-lineáris modell az ajánlott. Indok: Cukor–Jurković (2010, 6. o.)
    # 46 kísérleten a genetikus programozás a forgácsolóerőre és az érdességre pontosabb volt, az ÉLTARTAMRA azonban a
    # legkisebb négyzetes regresszió.
    ll = next((x for x in ered if x.kod == "loglin"), None)
    sj = j.stat()
    ajanlott = "szimbolikus"
    osszevetes = None
    if ll is not None and np.isfinite(ll.stat()["loo_mse"]) and np.isfinite(sj["loo_mse"]):
        sl = ll.stat()
        se = sj["loo_mse_se"] if np.isfinite(sj["loo_mse_se"]) else 0.0
        if sl["loo_mse"] <= sj["loo_mse"] + se:
            ajanlott = "loglin"
        osszevetes = {"szimbolikus": {"rmse": sj["loo_rmse"], "atlag_pct": sj["loo_atlag_pct"]},
                      "loglin": {"rmse": sl["loo_rmse"], "atlag_pct": sl["loo_atlag_pct"]}, "ajanlott": ajanlott}
        hibak = (f"a félretett pontokon RMSE(ln T) {_rmse(j)} vs {_rmse(ll)}, átlagos eltérés T-ben "
                 f"{_pct_atlag(j)} % vs {_pct_atlag(ll)} %")
        if ajanlott == "loglin":
            uzenet.append(f"A szimbolikus képlet nem érdemben pontosabb a log-lineáris (Taylor-típusú) modellnél ({hibak}) – "
                          "az ajánlott modell ezért a log-lineáris, ezzel számol az optimálás. A képlet a Részletekben "
                          "látható, és átvehető a „Saját képletem van” útra.")
        else:
            uzenet.append(f"A szimbolikus képlet érdemben pontosabb a log-lineáris (Taylor-típusú) modellnél ({hibak}).")
    lj = alap_legjobb(ered)
    if lj is not None and lj.kod != "loglin":
        sa = lj.stat()
        if sa["loo_mse"] + sa["loo_mse_se"] < sj["loo_mse"]:
            uzenet.append(f"Ugyanazokkal a kereszt-validációs hajtásokkal az alapmód legjobb modellje ({lj.nev}) pontosabb "
                          f"(RMSE(ln T) {_rmse(lj)} vs {_rmse(j)}) – a szimbolikus képlet itt nem javít; érdemes az "
                          "alapmódot használni.")
    if r.taylor_nyert:
        uzenet.append("A szimbolikus keresés a Taylor-alaknál (hatványfüggvény) jobbat nem talált – a pontok a klasszikus "
                      "összefüggést követik.")
    stab = r.stabilitas
    if stab is not None and not stab["stabil"]:
        uzenet.append(f"A képletalak bizonytalan: a keresést {stab['futasok']} különböző véletlenszám-maggal megismételve "
                      f"csak {stab['egyezo']} futás adott a választottal egyenértékű képletet (a genetikus programozás "
                      "véletlenszerű keresés) – több pont vagy kisebb mérési szórás kellene a képlet alakjának "
                      "megbízható kiválasztásához. A futások képletei a Részletekben.")

    if ajanlott == "loglin":
        modell, loo_full = loglinearis.illeszt(lnT, lnX, jo, w)
        ll.modell = modell                       # a táblában a kereszt-validált maradék marad (méltányos összevetés)
        maradek = ll.loo
    else:
        modell, maradek = szimb, r.cv_maradek
    _burok_es_doboz(modell, V, uzenet)
    if modell is not szimb:
        szimb.doboz, szimb.burok = dict(modell.doboz), modell.burok      # az átvételhez a pontok doboza
    t = t.copy()
    t["loo_maradek_lnT"] = maradek
    t["loo_pct"] = 100 * np.expm1(-maradek)
    if modell.burok is not None:
        t["burkon_belul"] = modell.burok.tavolsag(**{k: V[k] for k in modell.burok.tengelyek}) <= 1e-9
    _forras_szint(t, uzenet)
    for mm in {id(modell): modell, id(szimb): szimb}.values():
        mm.n_pont = n
        mm.forras = _forras_osszegzes(t)
    info = {"keplet": szimb.szovegek, "meret": r.meret_valasztott, "hajtas": sz.K_HAJTAS, "ajanlott": ajanlott,
            "osszevetes": osszevetes, "stabilitas": stab,
            "hiba_gorbe": {int(s): [float(a), float(b)] for s, (a, b) in r.hiba_gorbe.items()},
            "jeloltek": [{"keplet": x["szovegek"]["szep"], "latex": x["szovegek"]["latex"],
                          "program": x["szovegek"]["program"], "meret": int(x["meret"]),
                          "cv_rmse": float(np.sqrt(x["cv_mse"])) if np.isfinite(x["cv_mse"]) else None,
                          "tanito_rmse": x.get("tanito_rmse"),
                          "hiheto": bool(x["hiheto"]), "ok": x["ok"], "valasztott": bool(x["valasztott"])}
                         for x in sorted(r.jeloltek, key=lambda x: x["meret"])]}
    return ModellEredmeny(modell, ajanlott, ered, jo, allando, t, uzenet, szimbolikus=info)


# ---------------------------------------------------------------------- U1: nő-e az éltartam a vágósebességgel?
# Ugyanaz a szabály, mint a „Saját képlet” úton (feladatleiro._keplet_hihetoseg, S41): 400 log-egyenletes minta az érvényességi
# tartományban (itt: a pontok doboza), vc × 1,01 → ha a minták > 5 %-án NŐ a T, figyelmeztetés. Csak FIGYELMEZTETÉS: a valós,
# nem monoton éltartam lehetséges (Horváth–Somló 1979, 91–96. o.; Ráczkövi 2010, 134. o.). A befolyásos pont(ok) keresése
# egyenkénti (majd páronkénti) kihagyással és újraillesztéssel – SAJÁT (S54).
HIHETO_MINTA, HIHETO_LEPES, HIHETO_ARANY = 400, 1.01, 0.05


def _no_arany(modell, minta: Dict[str, np.ndarray], meredekseg: bool = False, fo: str = "vc"):
    """A minták hányad részén nő a modell ln T-je, ha a fő változó (alapból vc) 1 %-kal nő (NaN, ha nem értékelhető).
    meredekseg=True: a (arány, átlagos d ln T / d ln vc) pár – a befolyásos pontok sorrendjéhez."""
    with np.errstate(all="ignore"):
        l1 = np.asarray(modell.lnT(minta), float)
        l2 = np.asarray(modell.lnT({**minta, fo: minta[fo] * HIHETO_LEPES}), float)
    jo = np.isfinite(l1) & np.isfinite(l2)
    a = float(np.mean(l2[jo] > l1[jo] + 1e-12)) if jo.any() else np.nan
    if not meredekseg:
        return a
    return a, (float(np.mean(l2[jo] - l1[jo]) / np.log(HIHETO_LEPES)) if jo.any() else np.nan)


def _hiheto_minta(V: Dict[str, np.ndarray], seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {k: np.exp(rng.uniform(np.log(np.min(x)), np.log(np.max(x)), HIHETO_MINTA)) for k, x in V.items()}


def _ujraillesztett(kod, val_modell, lnT, lnX, jo, w, m, fo="vc"):
    """A választott modell(típus) újraillesztve a pontok egy részhalmazára (m: maszk) – a befolyás vizsgálatához.
    GP: rögzített hiperparaméterekkel, RBF: rögzített simítással (olcsó); Colding helyett log-lineáris (S54)."""
    if kod == "gp":
        return GPModell(lnT[m], lnX[m], jo, w[m], hiper=(val_modell.ell, val_modell.sf2, val_modell.sn2))
    if kod == "rbf":
        return RBFModell(lnT[m], lnX[m], jo, simitas=val_modell.simitas)
    if kod == "szakaszos":
        r = szakaszos.illeszt(lnT[m], lnX[m], jo, w[m], loo=False, bootstrap=0, fo=fo)
        return r[0] if r is not None else None
    return loglinearis.illeszt(lnT[m], lnX[m], jo, w[m])[0]


def _pont_leiras(t, i, fo="vc", egyseg="m/min") -> str:
    sz = lambda v: f"{v:.4g}".replace(".", ",")
    r = t.iloc[i]
    hol = str(r.get("eredeti", "") or "").strip()
    egys = f" {egyseg}" if egyseg else ""
    return (f"{hol + ' – ' if hol else f'{i + 1}. pont – '}{fo} {sz(r[fo])}{egys}, T {sz(r['T'])} min")


def _tiszta_hiba(lnT, t, jo):
    """Az ismétlések (azonos beállítású pontok) összevont szórása ln T-ben, vagy None."""
    kulcs = t[jo].round(10).astype(str).agg("|".join, axis=1).to_numpy()
    ss, df = 0.0, 0
    for k in np.unique(kulcs):
        y = lnT[kulcs == k]
        if len(y) >= 2:
            ss += float(np.sum((y - y.mean()) ** 2))
            df += len(y) - 1
    return (np.sqrt(ss / df), kulcs) if df else (None, kulcs)


def sebesseg_hihetoseg(val, Vm, lnT, lnX, jo, w, t, fo="vc", egyseg="m/min") -> List[str]:
    """U1 (CLAUDE.md, 2026-11-18): figyelmeztetés, ha a választott modell szerint az éltartam a vágósebességgel nő, a
    befolyásos pont(ok) megnevezésével és – ha van ismétlés – a pont eltérésének összevetésével a mérési szórással."""
    if fo not in Vm or val.modell is None:
        return []
    f0 = _no_arany(val.modell, _hiheto_minta(Vm), fo=fo)
    if not np.isfinite(f0) or f0 <= HIHETO_ARANY:
        return []
    n = len(lnT)
    w = np.ones(n) if w is None else np.asarray(w, float)
    kod = val.kod if val.kod != "colding" else "loglin"
    minta = _hiheto_minta({k: t[k].to_numpy(float) for k in jo})
    tetel = []                                      # (arány a pont nélkül, átlagos meredekség, index)
    for i in range(n):
        m = np.arange(n) != i
        try:
            mod = _ujraillesztett(kod, val.modell, lnT, lnX, jo, w, m, fo)
            f, s = _no_arany(mod, minta, True, fo) if mod is not None else (np.nan, np.nan)
        except Exception:
            f, s = np.nan, np.nan
        tetel.append((f, s if np.isfinite(s) else np.inf, i))
    # sorrend: a pont nélkül a legkisebb a növekedési arány, azon belül a legerősebben csökkenő összefüggés
    egyes = sorted(x for x in tetel if np.isfinite(x[0]) and x[0] <= HIHETO_ARANY)
    bunos, egyutt = [x[2] for x in egyes[:2]], False
    if not bunos:                                   # két pont együtt? (a legnagyobb hatású ötből)
        jelolt = [x[2] for x in sorted(x for x in tetel if np.isfinite(x[0]))[:5]]
        parok = []
        for a in range(len(jelolt)):
            for b in range(a + 1, len(jelolt)):
                m = ~np.isin(np.arange(n), [jelolt[a], jelolt[b]])
                try:
                    mod = _ujraillesztett(kod, val.modell, lnT, lnX, jo, w, m, fo)
                    f = _no_arany(mod, minta, fo=fo) if mod is not None else np.nan
                except Exception:
                    f = np.nan
                if np.isfinite(f) and f <= HIHETO_ARANY:
                    parok.append((f, jelolt[a], jelolt[b]))
        if parok:
            _, a, b = min(parok)
            bunos, egyutt = [a, b], True
    mivel = "a vágósebességgel" if fo == "vc" else f"a(z) {fo} fő változóval"
    szoveg = f"Az éltartam a modell szerint {mivel} NŐ (a tartomány {100 * f0:.0f}%-án)."
    if bunos:
        lr = [_pont_leiras(t, i, fo, egyseg) for i in bunos]
        if egyutt:
            szoveg += f" Ez két pontból együtt adódik: {lr[0]}; {lr[1]} – nélkülük a szokásos csökkenő összefüggés jön ki."
        elif len(bunos) > 1:
            szoveg += (f" Ez főként ebből a pontból adódik: {lr[0]} – nélküle a szokásos csökkenő összefüggés jön ki; "
                       f"hasonlóan hat ez is: {lr[1]}.")
        else:
            szoveg += f" Ez főként ebből a pontból adódik: {lr[0]} – nélküle a szokásos csökkenő összefüggés jön ki."
        s_pe, kulcs = _tiszta_hiba(lnT, t, jo)
        e = val.loo if val.loo is not None else np.full(n, np.nan)
        el = [abs(e[i]) for i in bunos if np.isfinite(e[i])]
        k2 = lambda v: f"{v:.2f}".replace(".", ",")
        if s_pe is not None and el:
            nagy = [x > s_pe for x in el]
            szoveg += (f" {'Eltérésük' if len(el) > 1 else 'Eltérése'} a többi pontból jósolttól "
                       f"{' és '.join(k2(x) for x in el)} (ln T-ben), a mérési szórás az "
                       f"ismétlésekből {k2(s_pe)} – " + ("nagyobb a mérési szórásnál" if all(nagy) else
                                                         "nem nagyobb a mérési szórásnál" if not any(nagy) else
                                                         "részben nagyobb a mérési szórásnál"))
            nincs = [i for i in bunos if int(np.sum(kulcs == kulcs[i])) == 1]
            szoveg += ((("; ezeknél a beállításoknál" if len(bunos) > 1 else "; ennél a beállításnál") + " nincs ismétlés.")
                       if len(nincs) == len(bunos) else ".")
        elif s_pe is None:
            szoveg += " Ismétlés nincs a pontok között, ezért a mérési szórás nem ismert."
        szoveg += (" Ellenőrizd ezt a mérést (ismétlés, eltérő lapka, élrátét?). Ha valós jelenség, az optimum emiatt a "
                   "tartomány szélére kerülhet.")
    else:
        szoveg += (" Ez nem egy-két ponton múlik, több pont mutatja – lehet valós jelenség (pl. nem monoton éltartam, "
                   "élrátét-tartomány). Ellenőrizd a méréseket; ha valós, az optimum emiatt a tartomány szélére kerülhet.")
    return [szoveg]


def _he_pontokra(t, muveletelem, g, szerszam):
    """A pontok egyenértékű forgácsvastagsága, ha a feladatban értelmezett: általános műveletnél a felhasználó he-képletéből,
    a beépített külső hosszesztergálásnál a Woxén-képletből (rε kell). None + ok, ha nem értelmezett."""
    fv = getattr(muveletelem, "he_pontokra", None)
    if fv is not None:
        he = fv(t, g, szerszam)
        if he is None:
            # U2 (2026-11-18): műveletfüggetlen megfogalmazás (a Colding-modell a he-n keresztül értelmezett)
            return None, ("nincs megadva az egyenértékű forgácsvastagság (he) – „he” nevű képletes segédmennyiségként "
                          "adható meg, ha a művelethez értelmezett")
        return he, ""
    if muveletelem.kod != "hosszesztergalas" or szerszam is None or szerszam.r_eps is None:
        return None, "csak ha a he (egyenértékű forgácsvastagság) számolható – esztergálásnál a csúcssugár (rε) kell"
    from ..muveletelem.esztergalas import woxen_he
    return woxen_he(t["f"].to_numpy(float), t["ap"].to_numpy(float), szerszam.r_eps, szerszam.kappa_r), ""


def _colding_jelolt(t, muveletelem, szerszam, w, g=None, fo="vc", colding_ok=True) -> Jelolt:
    from ..illesztes import colding_illesztes_he
    he, ok = _he_pontokra(t, muveletelem, g or {}, szerszam)
    if he is None:
        return Jelolt("colding", None, None, 5, False, ok)
    if not colding_ok:                               # D6: tartalékként választott fő változóval nem jelölt
        return Jelolt("colding", None, None, COLDING_K, False, COLDING_FO_UZENET)
    if fo not in t:
        return Jelolt("colding", None, None, COLDING_K, False, f"a fő változó ({fo}) nem szerepel a pontokban")
    vc, T = t[fo].to_numpy(float), t["T"].to_numpy(float)
    t["he"] = he
    if not np.all(np.isfinite(he)) or np.any(he <= 0):
        return Jelolt("colding", None, None, 5, False, "a he képlete nem ad pozitív értéket minden pontban")
    if len(T) < 2 * COLDING_K or np.ptp(np.log(he)) < 1e-6:
        return Jelolt("colding", None, None, COLDING_K, False, f"legalább {2 * COLDING_K} pont és változó he kell")
    c = colding_illesztes_he(vc, he, T, irany="lnT")
    if c is None or not c["nevezo_pozitiv"]:
        return Jelolt("colding", None, None, COLDING_K, False, "nem illeszthető (a nevező nem pozitív)")
    mod = ColdingEltartam(c["K"], c["H"], c["M"], c["N0"], c["L"], vnev=fo)
    loo = np.full(len(T), np.nan)
    for i in range(len(T)):
        m = np.arange(len(T)) != i
        ci = colding_illesztes_he(vc[m], he[m], T[m], irany="lnT")
        if ci is not None:
            l = ColdingEltartam(ci["K"], ci["H"], ci["M"], ci["N0"], ci["L"], vnev=fo).lnT({fo: vc[i], "he": he[i]})
            loo[i] = np.log(T[i]) - float(l)
    j = Jelolt("colding", mod, loo, COLDING_K, len(T) >= 2 * COLDING_K, suly=w)
    nj = int(np.sum(~np.isfinite(loo)))
    if nj:
        j.ok = f"{nj} pont LOO-ban nem jósolható (negatív nevező – extrapoláció he-ben)"
        if nj > 0.1 * len(T):
            j.valaszthato = False
    return j

def _szakaszos_jelolt(lnT, lnX, jo, w, n, seed=0, fo="vc", egyseg=None) -> Jelolt:
    K_min = szakaszos.parameterszam(len(jo), 1)
    if fo not in jo:
        return Jelolt("szakaszos", None, None, K_min, False,
                      "a vágósebesség nem változik" if fo == "vc" else f"a(z) {fo} (fő változó) nem változik")
    if not szakaszos.megengedett_toresszamok(n, len(jo)):
        return Jelolt("szakaszos", None, None, K_min, False, f"legalább {2 * K_min} pont kell (n ≥ 2K)")
    r = szakaszos.illeszt(lnT, lnX, jo, w, seed=seed, fo=fo, egyseg=egyseg)
    if r is None:
        return Jelolt("szakaszos", None, None, K_min, False,
                      f"szakaszonként legalább {szakaszos.MIN_PONT} különböző {fo}-értékű pont kell")
    mod, loo, K = r
    j = Jelolt("szakaszos", mod, loo, K, True, suly=w)
    if any(m >= 0 for m in mod.meredeksegek()):
        j.valaszthato, j.ok = False, f"egy szakaszban a T nem csökken a(z) {fo}-vel (fizikailag nem hihető)"
    elif mod.boot_arany is not None and mod.boot_arany < szakaszos.BOOTSTRAP_MIN_ARANY:
        j.ok = (f"a bootstrap-mintáknak csak {100 * mod.boot_arany:.0f}%-án illeszthető – a bizonytalansági sáv "
                "kevés mintán alapul")
    return j

def _pct(j):
    return f"{j.stat()['loo_median_pct']:.1f}".replace(".", ",")


def _pct_atlag(j):
    return f"{j.stat()['loo_atlag_pct']:.1f}".replace(".", ",")


def _rmse(j):
    return f"{j.stat()['loo_rmse']:.3f}".replace(".", ",")


def gorbultseg(lnT, lnX, jo, w=None, tengely=None, fo: str = "vc") -> Optional[float]:
    """J3 – modelldiagnosztika: a log-lineáris modellhez egy (ln u − átlag)² tagot adva szignifikáns-e (p-érték, t-próba);
    u alapból a vc, vagy a megadott `tengely` (pl. ln he – a Colding-féle H-görbe). Kis p → az adatok log-log ábrán nem
    egyenes (sík) mentén vannak, a Taylor-alak nem elég. None, ha nem vizsgálható.
    Szint: p < 0,05 – az ISO 3685:1993 F mellékletének példájában használt 95 %-os szint (F.5 táblázat, 42. o.); a
    „legalább 4 különböző szint” feltétel SAJÁT (S25)."""
    from scipy import stats
    if tengely is None and fo not in jo:
        return None
    n = len(lnT)
    lv = lnX[:, list(jo).index(fo)] if tengely is None else np.asarray(tengely, float)
    X2 = np.column_stack([lnX, (lv - lv.mean()) ** 2])
    if n < X2.shape[1] + 3 or np.ptp(lv) < 1e-9:
        return None
    # legalább 4 különböző szint kell: 3 szintnél a négyzetes tagot egy-egy szélső pont határozná meg (pl. gyártói
    # katalógus 3 előtolás-oszlopa) – abból görbületre következtetni megalapozatlan volna [hibakeresés, 2026-11-10]
    if len(np.unique(np.round(lv, 6))) < 4:
        return None
    try:
        mod, _ = loglinearis.illeszt(lnT, X2, [*jo, "_vc2"], w)
    except ValueError:
        return None
    if mod.s is None or mod.df <= 0:
        return None
    se = float(np.sqrt(mod.cov[-1, -1]))
    if se <= 0:
        return None
    return float(2 * stats.t.sf(abs(mod.b["_vc2"] / se), mod.df))


def _magyarazat(ered, val, kenyszeritett, muveletelem, lnT, lnX, jo, w, t, fo="vc") -> List[str]:
    """J2/J3: miért ez a modell – mondatok a felületnek (a legjobb LOO-jelölt, a Colding helyzete, görbültség)."""
    ki = []
    jok = [j for j in ered if j.valaszthato and j.modell is not None and np.isfinite(j.stat()["loo_mse"])]
    if not kenyszeritett and jok:
        legjobb = min(jok, key=lambda j: j.stat()["loo_mse"])
        if legjobb.kod != val.kod:
            ki.append(f"A legkisebb kihagyásos hibájú jelölt a(z) {legjobb.nev} ({_pct(legjobb)}%), de a(z) {val.nev} "
                      f"({_pct(val)}%) ettől egy standard hibán belül van, ezért az egyszerűbb maradt "
                      "(egy-standard-hiba szabály).")
    c = next((j for j in ered if j.kod == "colding"), None)
    he_ertelmes = bool(getattr(muveletelem, "van_he", lambda: muveletelem.kod == "hosszesztergalas")())
    if c is not None and val.kod != "colding" and ("f" in jo or "fz" in jo):    # he csak változó előtolásnál számít
        if c.modell is None and he_ertelmes:
            ki.append(f"A Colding-modell nem jelölt: {c.ok}.")
        elif c.modell is None and {"f", "ap"} <= set(muveletelem.eltartam_valtozok):
            ki.append("A Colding-modellhez add meg az egyenértékű forgácsvastagság (he) képletét segédmennyiségként "
                      "(az esztergálási sablon „he” sora; rε és κr kell hozzá).")
        elif c.modell is not None and c.valaszthato:
            ki.append(f"A Colding-modell kihagyásos hibája {_pct(c)}%, a választotté {_pct(val)}%.")
    ph = gorbultseg(lnT, lnX, jo, w, np.log(t["he"].to_numpy(float))) if "he" in t else None
    if ph is not None and ph < 0.05:
        # a négyzetes tag szignifikanciája GÖRBÜLETET jelez, nem feltétlenül nem monoton menetet [javítva, 2026-11-10]
        ki.append(f"Az éltartam az egyenértékű forgácsvastagság (he) szerint log-log ábrán görbül (ilyet ír le a "
                  f"Colding-féle H-görbe; a négyzetes tag szignifikáns, p = {ph:.3f}) – ".replace(".", ",", 1)
                  + ("a Colding-modell ezt leírja." if val.kod == "colding" else
                     "a Taylor-alak ezt nem írja le; a Colding-modell jobban illeszkedhet."))
    p = gorbultseg(lnT, lnX, jo, w, fo=fo)
    if p is not None and p < 0.05:
        ki.append(f"Az adatok log-log ábrán nem egyenes mentén vannak (a görbültségi tag szignifikáns, p = {p:.3f}) – "
                  .replace(".", ",", 1) + ("a választott modell ezt kezeli." if val.kod != "loglin" else
                                           "a Taylor-alak nem elég; több ponttal a szakaszos, a Colding- vagy a "
                                           "Gauss-folyamat-modell jobban illeszkedhet."))
    return ki