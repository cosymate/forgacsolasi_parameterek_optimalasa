"""A forgácsolási folyamat leíró egyenletei.

Mértékegységek a teljes programban:
    vc  m/min      f  mm/ford     ap  mm      D  mm
    T   min        F  N           P   kW      Ra µm
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------
# Érvényességi tartomány
# --------------------------------------------------------------------------
@dataclass
class Tartomany:
    """Egy modell érvényességi tartománya. None = nincs korlát."""
    vc_min: Optional[float] = None
    vc_max: Optional[float] = None
    f_min: Optional[float] = None
    f_max: Optional[float] = None
    ap_min: Optional[float] = None
    ap_max: Optional[float] = None

    def tartalmazza(self, vc, f, ap):
        """Elemenkénti logikai tömb: a pont a tartományon belül van-e."""
        ok = np.ones(np.broadcast(vc, f, ap).shape, dtype=bool)
        for ertek, also, felso in ((vc, self.vc_min, self.vc_max),
                                   (f, self.f_min, self.f_max),
                                   (ap, self.ap_min, self.ap_max)):
            if also is not None:
                ok &= np.asarray(ertek) >= also * (1 - 1e-9)
            if felso is not None:
                ok &= np.asarray(ertek) <= felso * (1 + 1e-9)
        return ok


@dataclass
class Burok:
    """A mérési pontok log-térbeli konvex burka (B2). A tengelyenkénti „doboz” elrejti az extrapolációt, ha a mérések
    nem töltik ki a teret (M03: átlós elrendezés, a burok a doboz ~11%-a); a burok a valódi „mért” tartomány.

    Ábrázolás: a burok lapjainak egyenletei, n·x + b ≤ 0 belül (|n| = 1, scipy.spatial.ConvexHull), x = a tengelyek
    logaritmusa. Előjeles távolság: d(x) = max_i (n_i·x + b_i) – belül ≤ 0, kívül > 0 és folytonos, ezért a GA
    Deb-féle korlátkezelése folytonos sértést kap (egy pont a burkon belül van ⇔ d ≤ 0; ez egyenértékű a Delaunay
    find_simplex ≥ 0 próbával). Az állandó (a méréseknél nem változó) tengelyen a távolság |ln x − ln x0|."""
    tengelyek: tuple                      # pl. ("vc", "f", "ap") vagy ("he", "vc")
    egyenletek: np.ndarray                # (lapok, változó tengelyek + 1)
    valtozo: tuple                        # a burokban szereplő (változó) tengelyek
    allando: dict                         # állandó tengely → ln x0
    pontok_szama: int = 0

    @classmethod
    def pontokbol(cls, **oszlopok):
        """Burok a mérési pontokból (tengelynév = értéktömb). ValueError, ha a pontok nem feszítenek ki burkot.
        A burok maga már k + 1 (nem egy síkba eső) pontból előáll (k = a változó tengelyek száma; az állandó tengely
        kimarad). A modellalkotás ennél eggyel több pontot kér (`valasztas._burok_es_doboz`, S47): k + 2 pontnál
        becsülhető a log-lineáris modell hibája is (N − p − 1 > 0; Hastie et al., 2009, 47. o.)."""
        from scipy.spatial import ConvexHull
        tengelyek = tuple(oszlopok)
        L = {k: np.log(np.asarray(v, dtype=float)) for k, v in oszlopok.items()}
        valtozo = tuple(k for k in tengelyek if np.ptp(L[k]) > 1e-9)
        allando = {k: float(L[k][0]) for k in tengelyek if k not in valtozo}
        if not valtozo:
            raise ValueError("A mérési pontok egybeesnek – nincs burok.")
        P = np.column_stack([L[k] for k in valtozo])
        if len(valtozo) == 1:
            lo, hi = P.min(), P.max()
            egy = np.array([[-1.0, lo], [1.0, -hi]])
        else:
            egy = ConvexHull(P).equations         # QhullError, ha a pontok egy alacsonyabb dimenziós síkban vannak
        return cls(tengelyek, egy, valtozo, allando, len(P))

    def lapok(self, **ertekek):
        """Lapolnként az n·x + b érték (utolsó tengely: a lapok; állandó tengelyenként még ±(ln x − ln x0)).
        Mindegyik ≤ 0 ⇔ a pont a burkon belül; a log-térben mind affin (az egzakt megoldó külön korlátként használja)."""
        x = {k: np.asarray(ertekek[k], dtype=float) for k in self.tengelyek}
        alak = np.broadcast(*x.values()).shape
        X = np.stack([np.broadcast_to(np.log(x[k]), alak) for k in self.valtozo], axis=-1)
        L = [X @ self.egyenletek[:, :-1].T + self.egyenletek[:, -1]]
        for k, x0 in self.allando.items():
            d = np.broadcast_to(np.log(x[k]) - x0, alak)[..., None]
            L += [d, -d]
        return np.concatenate(L, axis=-1)

    def tavolsag(self, **ertekek):
        """Előjeles távolság a log-térben (≤ 0: a burkon belül). Az értékek tömbök (broadcast)."""
        return np.max(self.lapok(**ertekek), axis=-1)


# --------------------------------------------------------------------------
# Éltartam: kiterjesztett Taylor-egyenlet  T^m = Cv / (vc · f^yv · ap^xv)
# --------------------------------------------------------------------------
@dataclass
class TaylorModell:
    Cv: float
    m: float
    yv: float = 0.0
    xv: float = 0.0
    tartomany: Tartomany = field(default_factory=Tartomany)
    vb_krit: Optional[float] = None
    azonosito: str = ""
    burok: Optional[Burok] = None    # a mérési pontok konvex burka (ln vc, ln f, ln ap); az adatbázis csatolja
    tipus = "taylor_kiterjesztett"   # az éltartam-modell variánsa (osztályszintű, nem mező)
    burok_korlat = False             # alapból a burok csak JELZÉS, a keresési tér a doboz (DÖNTÉS, 2026-10-04)

    def burok_tavolsag(self, vc, f, ap):
        """Előjeles log-távolság a mérési pontok konvex burkától (≤ 0 belül); None, ha nincs burok."""
        return None if self.burok is None else self.burok.tavolsag(vc=vc, f=f, ap=ap)

    def ervenyes(self, vc, f, ap):
        """A pont a modell érvényességi tartományán belül van-e (elemenként)."""
        return self.tartomany.tartalmazza(vc, f, ap)

    def eltartam(self, vc, f, ap):
        """Éltartam (min) adott vágóadatoknál."""
        return (self.Cv / (vc * np.power(f, self.yv) * np.power(ap, self.xv))) ** (1.0 / self.m)

    def sebesseg(self, T, f, ap):
        """Az adott éltartamhoz tartozó vágósebesség (m/min)."""
        return self.Cv / (np.power(T, self.m) * np.power(f, self.yv) * np.power(ap, self.xv))

    def m_hatekony(self, f, ap):
        """A helyi Taylor-kitevő (vc·T^m = állandó rögzített f, ap mellett) – itt állandó."""
        return self.m

    def ervenyes_doboz(self, ap):
        """Az érvényességi tartomány a vc–f síkon az adott ap-nél: (vc_min, vc_max, f_min, f_max); None = nincs korlát."""
        t = self.tartomany
        return t.vc_min, t.vc_max, t.f_min, t.f_max

    def hataron(self, vc, f, ap):
        """Mely érvényességi határokon (1 %-on belül) ül a pont."""
        t, hatar = self.tartomany, []
        for nev, x, a_, b_ in (("vc", vc, t.vc_min, t.vc_max), ("f", f, t.f_min, t.f_max)):
            if a_ is not None and x <= a_ * 1.01: hatar.append(f"{nev}_min (érvényességi tartomány)")
            if b_ is not None and x >= b_ * 0.99: hatar.append(f"{nev}_max (érvényességi tartomány)")
        return hatar


# --------------------------------------------------------------------------
# Éltartam: Colding-egyenlet (egyenértékű forgácsvastagságon alapuló, nem hatványfüggvény)
# --------------------------------------------------------------------------
@dataclass
class ColdingModell:
    """Colding-egyenlet 5 állandóval (Johansson et al. 2018; Johansson 2019, 4.4. táblázat):

        ln vc = K − (X − H)²/(4M) − (N0 − L·X)·ln T,      X = ln he  (he: Woxén-féle egyenértékű forgácsvastagság)

    Az éltartam zárt alakban: ln T = (K − (X − H)²/(4M) − ln vc) / (N0 − L·X); csak N0 − L·X > 0 esetén értelmes
    (különben a pont nem megengedett). A he a szerszám geometriájától (rε, κr) függ, ezért azok a modell részei.
    Érvényességi tartomány: a mérések vc- és he-tartománya (a „nincs extrapoláció” elv a vc–he síkon); a Woxén-képlet
    ap > rε(1 − cos κr) mellett érvényes, kisebb fogásmélység TILTOTT. he < he_H = e^H a parabola bal ága (jelzendő)."""
    K: float
    H: float
    M: float
    N0: float
    L: float
    r_eps: float
    kappa_r_deg: float
    tartomany: Tartomany = field(default_factory=Tartomany)     # vc_min, vc_max (f, ap: nem korlát)
    he_min: Optional[float] = None
    he_max: Optional[float] = None
    vb_krit: Optional[float] = None
    azonosito: str = ""
    burok: Optional[Burok] = None    # a mérési pontok konvex burka (ln he, ln vc)
    ap_mert_min: Optional[float] = None   # a mérések legkisebb fogásmélysége – alatta jelzés (DÖNTÉS 5b-(4), 2026-10-05)
    tipus = "colding"
    burok_korlat = True              # Coldingnál a burok a keresési tér (dobozban abszurd T-k jönnek; DÖNTÉS, 2026-10-04)

    def burok_tavolsag(self, vc, f, ap):
        return None if self.burok is None else self.burok.tavolsag(he=self.he(f, ap), vc=vc)

    def __post_init__(self):
        # a fogásmélység alsó határa a Woxén-képlet érvényessége: ap > rε(1 − cos κr) (a fogástervezés is ehhez igazodik)
        ap_also = self.ap_also() * (1 + 1e-6)
        if self.tartomany.ap_min is None or self.tartomany.ap_min < ap_also:
            self.tartomany = Tartomany(self.tartomany.vc_min, self.tartomany.vc_max, self.tartomany.f_min,
                                       self.tartomany.f_max, ap_also, self.tartomany.ap_max)

    @property
    def he_H(self):
        return float(np.exp(self.H))

    def he(self, f, ap):
        from .folyamatmodul import ALAPERTELMEZETT
        return ALAPERTELMEZETT.ekvivalens_forgacsvastagsag(f, ap, self.r_eps, self.kappa_r_deg)

    def ap_also(self):
        """A legkisebb fogásmélység, amelynél a Woxén-képlet érvényes: rε(1 − cos κr)."""
        return self.r_eps * (1.0 - np.cos(np.radians(self.kappa_r_deg)))

    def m_hatekony(self, f, ap):
        """A helyi Taylor-kitevő rögzített f, ap (azaz he) mellett: N0 − L·ln he."""
        return self.N0 - self.L * np.log(self.he(f, ap))

    def _parabola(self, f, ap):
        X = np.log(self.he(f, ap))
        return self.K - (X - self.H) ** 2 / (4.0 * self.M), self.N0 - self.L * X

    def eltartam(self, vc, f, ap):
        with np.errstate(invalid="ignore", divide="ignore"):
            a, n = self._parabola(f, ap)
            return np.where(n > 0, np.exp((a - np.log(vc)) / np.where(n > 0, n, 1.0)), np.nan)

    def sebesseg(self, T, f, ap):
        a, n = self._parabola(f, ap)
        return np.exp(a - n * np.log(T))

    def ervenyes(self, vc, f, ap):
        vc, f = np.asarray(vc, dtype=float), np.asarray(f, dtype=float)
        ok = self.tartomany.tartalmazza(vc, f, ap) & (np.asarray(ap) > self.ap_also())
        with np.errstate(invalid="ignore"):
            he = self.he(f, ap)
            if self.he_min is not None:
                ok &= he >= self.he_min * (1 - 1e-9)
            if self.he_max is not None:
                ok &= he <= self.he_max * (1 + 1e-9)
            ok &= self.m_hatekony(f, ap) > 0
        return ok

    def f_he_bol(self, he_cel, ap):
        """Az az f, amelynél he(f, ap) = he_cel (a he f-ben szigorúan nő → felezéses keresés)."""
        lo, hi = 1e-4, 5.0
        for _ in range(80):
            k = 0.5 * (lo + hi)
            lo, hi = (k, hi) if self.he(k, ap) < he_cel else (lo, k)
        return 0.5 * (lo + hi)

    def ervenyes_doboz(self, ap):
        """A vc–he tartomány képe a vc–f síkon az adott ap-nél (a he f-ben monoton)."""
        t = self.tartomany
        if ap <= self.ap_also():
            return t.vc_min, t.vc_max, 1.0, 0.0          # üres doboz: a Woxén-képlet itt nem érvényes
        f_lo = self.f_he_bol(self.he_min, ap) if self.he_min is not None else None
        f_hi = self.f_he_bol(self.he_max, ap) if self.he_max is not None else None
        return t.vc_min, t.vc_max, f_lo, f_hi

    def hataron(self, vc, f, ap):
        t, hatar = self.tartomany, []
        he = float(self.he(f, ap))
        for nev, x, a_, b_ in (("vc", vc, t.vc_min, t.vc_max), ("he", he, self.he_min, self.he_max)):
            if a_ is not None and x <= a_ * 1.01: hatar.append(f"{nev}_min (Colding-tartomány)")
            if b_ is not None and x >= b_ * 0.99: hatar.append(f"{nev}_max (Colding-tartomány)")
        if he < self.he_H:
            hatar.append(f"he < he_H = {self.he_H:.3f} mm (a Colding-parabola bal ága)".replace(".", ","))
        if self.ap_mert_min is not None and ap < self.ap_mert_min * (1 - 1e-9):
            # a Woxén-érvényesség (≈ 0,87 mm) a matematikai alsó korlát; a mért tartomány alatt a he-feltevés tágít
            hatar.append(f"ap a mért tartományon kívül (ap < {self.ap_mert_min:g} mm) – a Colding he-feltevésén keresztül"
                         .replace(".", ","))
        return hatar


class EgyszeruTaylor(TaylorModell):
    """Egyszerű Taylor-egyenlet: T^m = C / vc. Csak a forrás rögzített előtolásánál és fogásmélységénél
    (f_ref, ap_ref) érvényes – ezeket az érvényességi tartomány adja (f_min = f_max, ap_min = ap_max).
    Az optimálás ilyenkor csak a vc-re fut, f = f_ref és ap = ap_ref rögzített."""
    tipus = "taylor_egyszeru"

    def __init__(self, C: float, m: float, tartomany: Tartomany, vb_krit: Optional[float] = None, azonosito: str = ""):
        t = tartomany
        if None in (t.f_min, t.f_max, t.ap_min, t.ap_max) or t.f_min != t.f_max or t.ap_min != t.ap_max:
            raise ValueError(f"{azonosito or 'Egyszerű Taylor-modell'}: a rögzített f_ref és ap_ref hiányzik "
                             "(a tartományban f_min = f_max és ap_min = ap_max kell) – a modell nem optimálható.")
        super().__init__(Cv=C, m=m, yv=0.0, xv=0.0, tartomany=tartomany, vb_krit=vb_krit, azonosito=azonosito)

    @property
    def f_ref(self):
        return self.tartomany.f_min

    @property
    def ap_ref(self):
        return self.tartomany.ap_min

    def hataron(self, vc, f, ap):
        """Csak a vc-határok (az f és az ap rögzített, nem „határon ül”)."""
        return [h for h in super().hataron(vc, f, ap) if h.startswith("vc")]

    @classmethod
    def levezetett(cls, kiterjesztett: TaylorModell, f_ref: float, ap_ref: float):
        """A kiterjesztett modellből a (f_ref, ap_ref) pontban „levezetett” egyszerű modell: C = Cv / (f^yv·ap^xv).
        Szemléltetéshez: mit veszít az optimálás, ha az f és az ap hatását figyelmen kívül hagyjuk."""
        t = kiterjesztett.tartomany
        return cls(C=kiterjesztett.Cv / (f_ref ** kiterjesztett.yv * ap_ref ** kiterjesztett.xv), m=kiterjesztett.m,
                   tartomany=Tartomany(t.vc_min, t.vc_max, f_ref, f_ref, ap_ref, ap_ref),
                   vb_krit=kiterjesztett.vb_krit, azonosito=f"{kiterjesztett.azonosito} (levezetett egyszerű)")


# --------------------------------------------------------------------------
# Forgácsolóerő
# --------------------------------------------------------------------------
@dataclass
class KienzleModell:
    """Fc = kc1.1 · b · h^(1−mc) · Kγ,  b = ap / sin κr,  h = f · sin κr

    Homlokszög-korrekció (Sandvik-gyakorlat, F14): Kγ = 1 − 0,01 · (γ − γ_ref), ahol γ a
    tartóba szerelt lapka effektív homlokszöge, γ_ref pedig az, amelyre kc1.1 érvényes
    (katalógusérték: 0°; saját mérésből illesztett érték: a mért szerszám γ-ja, így Kγ = 1).
    """
    kc11: float
    mc: float
    kappa_r_deg: float = 90.0
    gamma_deg: float = 0.0
    gamma_ref_deg: float = 0.0

    @property
    def homlokszog_tenyezo(self) -> float:
        return 1.0 - 0.01 * (self.gamma_deg - self.gamma_ref_deg)

    def ero(self, vc, f, ap):
        s = np.sin(np.radians(self.kappa_r_deg))
        return (self.kc11 * self.homlokszog_tenyezo * (ap / s) * np.power(f * s, 1.0 - self.mc)
                + 0.0 * vc)


@dataclass
class HatvanyEroModell:
    """Fc = C_F · ap^xF · f^yF · vc^zF   (Horváth–Somló-féle általános alak)"""
    CF: float
    xF: float
    yF: float
    zF: float = 0.0

    def ero(self, vc, f, ap):
        return self.CF * np.power(ap, self.xF) * np.power(f, self.yF) * np.power(vc, self.zF)


# --------------------------------------------------------------------------
# Felületi érdesség
# --------------------------------------------------------------------------
@dataclass
class GeometriaiRa:
    """Elméleti érdesség: Ra ≈ f² / (32 · rε) · 1000 µm. Becslés, a valós érték jellemzően nagyobb."""
    r_eps: float
    cimke: str = "becsült"

    def ra(self, vc, f, ap):
        return np.power(f, 2) / (32.0 * self.r_eps) * 1000.0 + 0.0 * vc * ap


@dataclass
class HatvanyRa:
    """Empirikus érdesség: Ra = C · f^b (µm), a b kitevő a fogásmélységtől függhet (két mért szint között ln ap-ben
    lineárisan interpolálva, a szinteken túl állandó). Alapértékek: Gombár (2026) C45-mérései (Mendeley Data,
    doi:10.17632/yz37pvtztx.1, 5_DOE_RzRa lap, vc = 351,7 m/min, 5 ismétlés átlaga): C = 31,5 µm/mm^b,
    b = 1,37 (ap 0,1) ill. 1,26 (ap 3,0). Más lapka (KNUX 190408) – csak érzékenységvizsgálathoz (B6), nem fő modell."""
    C: float = 31.5
    b_ap: tuple = ((0.1, 1.37), (3.0, 1.26))
    cimke: str = "empirikus (Gombár 2026)"

    def kitevo(self, ap):
        (a1, b1), (a2, b2) = self.b_ap
        t = np.clip((np.log(ap) - np.log(a1)) / (np.log(a2) - np.log(a1)), 0.0, 1.0)
        return b1 + t * (b2 - b1)

    def ra(self, vc, f, ap):
        return self.C * np.power(f, self.kitevo(ap)) + 0.0 * vc


@dataclass
class IllesztettRa:
    """ln Ra = b0 + b1·ln vc + b2·ln f + b3·ln ap, csak az érvényességi tartományon belül."""
    b0: float
    b1: float
    b2: float
    b3: float
    tartomany: Tartomany = field(default_factory=Tartomany)
    tartalek: Optional[GeometriaiRa] = None
    cimke: str = "illesztett"

    def ra(self, vc, f, ap):
        ertek = np.exp(self.b0 + self.b1 * np.log(vc) + self.b2 * np.log(f) + self.b3 * np.log(ap))
        if self.tartalek is not None:
            bent = self.tartomany.tartalmazza(vc, f, ap)
            ertek = np.where(bent, ertek, self.tartalek.ra(vc, f, ap))
        return ertek
