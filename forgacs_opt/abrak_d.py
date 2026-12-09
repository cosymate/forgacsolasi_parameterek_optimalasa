"""A D-terv ábrái (D.6): (1) éltartam-modell a pontokkal és a bizonytalansági sávval, (2) technológiai ablak (két döntési
változónál) a pontokkal, korlátokkal, optimumokkal és a referenciával, (3) a modelljelöltek kihagyásos hibája, (4) a
szimbolikus regresszió bonyolultság–hiba görbéje, (5) a 3. lépés előnézete.

Stílus (K-terv, 2026-11-29): a dolgozat ábraszabályai – `Claude verziók/abrak_kod/ABRASTILUS.md`, különösen a 10. pont
(az Áramlástan Tanszék „szép diagram” szabályai, a BME GPK-eltérésekkel): Palatino, fehér háttér, külső keret és
felső/jobb tengelyvonal nélkül, nyíl a tengelyvégen, halvány 0,5 pt-os segédrács, tizedesvessző, „jel, mértékegység”
tengelycím, Okabe–Ito színek (a modelleké rögzített: log-lineáris kék, szakaszos világoskék, Colding zöld, Gauss-folyamat
sárgásnarancs, RBF lila), színek mellett vonaltípus is (fekete-fehérben is olvasható), bizonytalanság hibasávval, kis
mintánál az egyedi pontok is. A diagramcím elmarad – a felület (és a dolgozat ábrafelirata) írja ki.
A régi B-terv ábrái (`forgacs_opt.abrak`) nem változtak."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from .eltartam.pontok import forras_cimke
from .optimum import elokeszit, ertekel, fo_nev

# --- Okabe–Ito színek (ABRASTILUS 10. pont) és tinták ------------------------------------------------------------------
KEK, NARANCS, SARGA, ZOLD, VKEK, LILA = "#0072B2", "#D55E00", "#E69F00", "#009E73", "#56B4E9", "#CC79A7"
FEHER, TINTA, TINTA2, HALVANY, RACS = "#ffffff", "#000000", "#4d4d4d", "#9a9a9a", "#d9d9d9"
TILTOTT = "#ececec"
# a modellek rögzített színe minden ábrán; a szimbolikus regresszióé az ABRASTILUS-ban nincs megadva → sötétszürke (S72)
MODELL_SZIN = {"loglin": KEK, "szakaszos": VKEK, "colding": ZOLD, "gp": SARGA, "rbf": LILA, "szimbolikus": "#444444"}
MODELL_NEV = {"loglin": "log-lineáris", "szakaszos": "szakaszos Taylor", "colding": "Colding",
              "gp": "Gauss-folyamat", "rbf": "RBF", "szimbolikus": "szimbolikus regresszió"}
# korlátgörbék: szín + vonaltípus (fekete-fehérben is megkülönböztethető); a képletes korlát sorszáma szerint
KORLAT_STILUS = [(NARANCS, "-"), (ZOLD, "--"), (LILA, "-."), (SARGA, (0, (5, 1.5, 1, 1.5, 1, 1.5))), (VKEK, "-"),
                 (KEK, "--")]
DPI_FAJL = 600                       # fájlba mentéskor (ABRASTILUS 6. pont)
DPI_KEP = 300                        # a felületen megjelenített / letölthető PNG (K-terv 3. pont)

FORRAS_JEL = {"katalogus": ("s", "katalógus"), "katalogus-szarmaztatott": ("D", "katalógus – származtatott"),
              "uzem": ("o", "üzemi"), "kalkulator": ("^", "kalkulátor"), "meres": ("v", "mérés"), "irodalom": ("P", "irodalom")}
FORRAS_JEL.update({nev: (jel, nev) for jel, nev in list(FORRAS_JEL.values())})   # D5: a magyar címkék is (pl. „katalógus”)
SZABAD_JELEK = ("o", "v", "^", "P", "X", "<", ">", "h")                  # szabad (egyéb) címkék jelei sorrendben

# a változók neve és jele a tengelycímekhez (ABRASTILUS 3–4. pont: dőlt jel és index, „jel, mértékegység”)
VALTOZO = {"vc": ("Forgácsolási sebesség", r"$v_c$"), "f": ("Előtolás", r"$f$"), "fz": ("Fogankénti előtolás", r"$f_z$"),
           "ap": ("Fogásmélység", r"$a_p$"), "ae": ("Fogásszélesség", r"$a_e$"), "he": ("Egyenértékű forgácsvastagság",
                                                                                          r"$h_e$")}
KORLAT_EXTRA = {"burok": (TINTA, ":", "Érvényességi tartomány (a mért pontok konvex burka)")}


def szam(x, tizedes=None):
    """Magyar számformátum: tizedesvessző, valódi mínuszjel."""
    s = f"{x:g}" if tizedes is None else f"{x:.{tizedes}f}"
    return s.replace(".", ",").replace("-", "−")


def _kerek(x) -> str:
    """Három értékes jegy, záró nullák nélkül: 0,35; 2,5; 0,402; 238."""
    return szam(float(f"{x:.3g}"))


def _nagy(s: str) -> str:
    return s[:1].upper() + s[1:]


def jel(nev: str) -> str:
    return VALTOZO.get(nev, (nev, nev))[1]


def tengelycim(nev: str, egyseg: str = "", cimke: str = "") -> str:
    """„Név jel, mértékegység” (ABRASTILUS 3. pont); ismeretlen változónál a felhasználó címkéje / neve."""
    if nev in VALTOZO:
        szoveg = f"{VALTOZO[nev][0]} {VALTOZO[nev][1]}"
    else:
        szoveg = (cimke if cimke and cimke != nev else nev)
        szoveg = szoveg[:1].upper() + szoveg[1:]
    return szoveg + (f", {egyseg}" if egyseg and egyseg not in ("–", "-") else "")


def _betu() -> str:
    for f in fm.findSystemFonts():
        fl = f.lower()
        if "pala" in Path(fl).name or "texgyrepagella" in fl:
            try:
                fm.fontManager.addfont(f)
            except Exception:
                pass
    elerheto = {f.name for f in fm.fontManager.ttflist}
    return next((n for n in ("Palatino Linotype", "TeX Gyre Pagella") if n in elerheto), "serif")


_BETU: Optional[str] = None


def _stilus():
    global _BETU
    if _BETU is None:
        _BETU = _betu()
    plt.rcParams.update({
        "font.family": _BETU, "font.size": 9.5, "mathtext.fontset": "custom", "mathtext.it": f"{_BETU}:italic",
        "mathtext.rm": _BETU, "axes.edgecolor": TINTA, "axes.labelcolor": TINTA, "axes.linewidth": 0.8,
        "xtick.color": TINTA, "ytick.color": TINTA, "xtick.labelcolor": TINTA, "ytick.labelcolor": TINTA,
        "axes.facecolor": FEHER, "figure.facecolor": FEHER, "savefig.facecolor": FEHER,
        "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True,
        "legend.frameon": False, "legend.fontsize": 8.5, "hatch.color": HALVANY, "hatch.linewidth": 0.5,
        "axes.formatter.use_locale": False,
    })


def _racs(ax, tengely="both"):
    ax.grid(True, which="major", axis=tengely, color=RACS, lw=0.5)
    ax.set_axisbelow(True)


def _nyil(ax, meret=4):
    """Nyíl a tengelyek végén (a növekedés iránya – ABRASTILUS 5. pont)."""
    ax.plot(1, 0, ">", color=TINTA, ms=meret, transform=ax.transAxes, clip_on=False)
    ax.plot(0, 1, "^", color=TINTA, ms=meret, transform=ax.transAxes, clip_on=False)


def _vesszo(tengely, tizedes=None):
    tengely.set_major_formatter(FuncFormatter(lambda v, _: szam(float(f"{v:.6g}"), tizedes)))


def _log_tengely(tengely, ertekek=(1, 1.5, 2, 3, 5, 7)):
    tengely.set_major_locator(LogLocator(base=10, subs=ertekek))
    tengely.set_major_formatter(FuncFormatter(lambda v, _: szam(float(f"{v:.3g}"))))
    tengely.set_minor_formatter(NullFormatter())


def _lent_jelmagyarazat(fig, ax, handles=None, ncol=1):
    """Jelmagyarázat az ábra alatt, a tengelyfeliratok alatt (nem fedi őket): a tight_layout UTÁN, ábra-koordinátában."""
    fig.tight_layout()
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    kw = {"handles": handles} if handles is not None else {"handles": ax.get_legend_handles_labels()[0]}
    if not kw["handles"]:
        return
    fig.legend(**kw, loc="upper left", bbox_to_anchor=(bb.x0, bb.y0 - 0.01), bbox_transform=fig.transFigure,
               ncol=ncol, fontsize=8.5, frameon=False)


def _seged_eltartam(fel) -> Dict:
    """Az éltartamban is szereplő (rögzített) segédmennyiségek: {név: (érték, egység)} – a görbe beállításának leírásához."""
    ki = {}
    for s in (fel.geometria or {}).get("segedmennyisegek") or []:
        if s.get("eltartam") and isinstance(s.get("ertek"), (int, float)) and not s.get("keplet"):
            ki[s["nev"]] = (float(s["ertek"]), s.get("egyseg", ""))
    return ki


def mentes(fig, fajl: Optional[str]):
    if fajl:
        Path(fajl).parent.mkdir(parents=True, exist_ok=True)
        for kit in (".png", ".pdf"):
            fig.savefig(Path(fajl).with_suffix(kit), dpi=DPI_FAJL, bbox_inches="tight")


def png(fig, dpi: int = DPI_KEP) -> bytes:
    """A felület képe (K-terv 3. pont: legalább 300 dpi)."""
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()


def _cimke_sorrend(t) -> list:
    return list(dict.fromkeys(t["forras"].map(forras_cimke))) if "forras" in t else []


def _forras_jel(fr, sorrend) -> tuple:
    """(jelölő, felirat) egy forráscímkéhez (D5: szabad címke). Ismert címke → rögzített jel; egyéb → a sorrend szerinti
    jel; üres címke → kör, felirat nélkül."""
    from .eltartam.pontok import forras_felirat
    c = forras_cimke(fr)
    if not c:
        return "o", ""
    if c in FORRAS_JEL:
        return FORRAS_JEL[c]
    i = sorrend.index(c) if c in sorrend else 0
    return SZABAD_JELEK[i % len(SZABAD_JELEK)], forras_felirat(c)


def _pont_felirat(nev: str, mod: str = "") -> str:
    alap = "Mért pontok" + (f" ({nev})" if nev else "")
    return alap + (f", {mod}" if mod else "")


def _x_opt(e, fel, cel="K_m"):
    o = e["optimumok"].get(cel) or e["optimumok"].get("t_m")
    return {v.nev: o[v.nev] for v in fel.muveletelem.valtozok} if o else None


def pontok_atszamitva(fel, t, x0: Dict, fo: str, g=None) -> Optional[np.ndarray]:
    """A mért pontok éltartama a görbe beállítására átszámítva (részmaradék-ábra): ha a pontok a fő változón kívül másban
    is különböznek (f, a_p, …), a nyers pont nem a görbén van. Az átszámított érték a görbe a pont fő-változó értékénél,
    eltolva a pont saját modellbeli eltérésével: T* = T_görbe(x_fo) · T_mért / T_modell(pont). None, ha nincs mit
    átszámítani (csak a fő változó változik), vagy az átszámítás nem lehetséges."""
    mod = fel.eltartam
    if not any(k != fo and k in t and np.ptp(np.log(t[k].to_numpy(float))) > 1e-9 for k in mod.valtozok):
        return None
    try:
        g = fel.muveletelem.geometria(fel.geometria) if g is None else g
        marad = np.log(t["T"].to_numpy(float)) - np.asarray(mod.lnT({k: t[k].to_numpy(float) for k in mod.valtozok}),
                                                            float)
        xp = {k: np.full(len(t), val) for k, val in x0.items()}
        xp[fo] = t[fo].to_numpy(float)
        gorbe = np.asarray(mod.lnT(fel.muveletelem.eltartam_bemenet(xp, g, fel.szerszam)), float)
        ki = np.exp(gorbe + marad)
        return ki if np.all(np.isfinite(ki)) else None
    except Exception:                         # az átszámítás csak szemléltet – hiba esetén a nyers pontok maradnak
        return None


def _beallitas_szoveg(ertekek: Dict, fo: str, egysegek: Dict) -> str:
    """„f = 0,402 mm/ford, a_p = 2,5 mm” – a görbe (a fő változón kívüli) beállítása."""
    return ", ".join(f"{jel(k)} = {_kerek(v)}" + (f" {egysegek.get(k)}" if egysegek.get(k) and egysegek.get(k) not in
                                                   ("–", "-") else "") for k, v in ertekek.items() if k != fo)


def eltartam_abra(fel, e: Dict, me=None, fajl: Optional[str] = None):
    """T(fő változó – alapból vc, D4) a költségoptimum többi változóértékénél; a burkoló görbék sávja (ha a modell ad);
    a pontok forrás szerint, a görbe beállítására átszámítva (teli jel) és nyersen (halvány jel)."""
    _stilus()
    g, szabad, rog, _ = elokeszit(fel)
    x0 = _x_opt(e, fel)
    if x0 is None:
        return None
    fo = fo_nev(fel)
    if fo not in x0:
        return None
    egysegek = {v.nev: v.egyseg for v in fel.muveletelem.valtozok}
    egys = egysegek.get(fo, "") or ""
    lo, hi = fel.eltartam.doboz.get(fo, szabad.get(fo, (x0[fo] / 2, x0[fo] * 2)))
    vc = np.geomspace(lo / 1.3, hi * 1.3, 200)
    x = {k: np.full_like(vc, v) for k, v in x0.items()}
    x[fo] = vc
    v = fel.muveletelem.eltartam_bemenet(x, g, fel.szerszam)
    lnT = np.asarray(fel.eltartam.lnT(v), float)
    s = fel.eltartam.lnT_szoras(v)
    kod = getattr(me, "valasztott", None) if me is not None else None
    szin = MODELL_SZIN.get(kod, KEK)
    fig, ax = plt.subplots(figsize=(6.3, 4.4))
    ax.axvspan(lo, hi, color="#f2f2f2", lw=0, zorder=0)
    if s is not None:                               # R3: a két burkoló görbe (95%-os előrejelzési sáv)
        z = (e.get("dontesi_sav") or {}).get("z", 1.96)
        ax.fill_between(vc, np.exp(lnT - z * s), np.exp(lnT + z * s), color=szin, alpha=0.15, lw=0)
        ax.plot(vc, np.exp(lnT - z * s), color=szin, lw=1.0, ls="--", label="Alsó burkoló (95 %, óvatos)")
        ax.plot(vc, np.exp(lnT + z * s), color=szin, lw=1.0, ls=":", label="Felső burkoló (95 %)")
    seged = _seged_eltartam(fel)
    beall = _beallitas_szoveg({**x0, **{k: v for k, (v, _) in seged.items()}}, fo,
                              {**egysegek, **{k: u for k, (_, u) in seged.items()}})
    ax.plot(vc, np.exp(lnT), color=szin, lw=2.0,
            label="Éltartam-modell" + (f" ({MODELL_NEV[kod]})" if kod in MODELL_NEV else "") + (f", {beall}" if beall else ""))
    if me is not None:
        t = me.tabla
        atszam = pontok_atszamitva(fel, t, x0, fo, g)
        for fr, csop in t.groupby(t["forras"].map(forras_cimke)):
            mk, nev = _forras_jel(fr, _cimke_sorrend(t))
            if atszam is None:
                ax.plot(csop[fo], csop["T"], mk, ms=6.5, mfc=FEHER, mec=TINTA, mew=1.2, ls="none",
                        label=_pont_felirat(nev))
            else:
                ix = t.index.get_indexer(csop.index)
                ax.plot(csop[fo], csop["T"], mk, ms=5, mfc="none", mec=HALVANY, mew=0.8, ls="none",
                        label=_pont_felirat(nev, "nyers (más beállításnál)"))
                ax.plot(csop[fo], atszam[ix], mk, ms=6.5, mfc=FEHER, mec=TINTA, mew=1.2, ls="none",
                        label=_pont_felirat(nev, "a görbe beállítására átszámítva"))
    for cel, mk, nev in (("K_m", "o", "Költségoptimum"), ("t_m", "D", "Időoptimum")):
        o = e["optimumok"].get(cel)
        if o:
            ax.plot(o[fo], o["T"], mk, ms=8.5, mfc=TINTA, mec=FEHER, mew=1.5, ls="none", zorder=6,
                    label=f"{nev}: {jel(fo)} = {szam(o[fo], 0 if o[fo] >= 10 else 3)}, $T$ = {szam(o['T'], 1)} min")
    ax.set_xscale("log"); ax.set_yscale("log")
    _log_tengely(ax.xaxis, (1, 1.5, 2, 3, 5, 7)); _log_tengely(ax.yaxis, (1, 2, 5))
    ax.set_xlabel(tengelycim(fo, egys) + "\n(logaritmikus skála; szürke sáv: a mért tartomány)")
    ax.set_ylabel("Éltartam $T$, min (logaritmikus skála)")
    _racs(ax); _nyil(ax)
    _lent_jelmagyarazat(fig, ax)
    mentes(fig, fajl)
    return fig


def elonezet_abra(e: Dict):
    """A 3. lépés előnézete (K-terv 1. pont): a modell egy szelete (a többi változó a pontok mediánján) a pontokkal; ha a
    pontok más változóban is különböznek, a pontok a szelet beállítására átszámítva (teli jel), a nyers pontok halványan.
    Bemenet: a `felulet.komponensek.osszefoglalo._elonezet` gyorsítótárazható szótára."""
    if "gorbe" not in e and "pontok" not in e:
        return None
    _stilus()
    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    gorbe, pontok = e.get("gorbe") or {}, e.get("pontok") or {}
    fo = gorbe.get("fo") or pontok.get("fo") or "vc"
    kod = e.get("valasztott")
    szin = MODELL_SZIN.get(kod, KEK)
    if gorbe:
        rog = gorbe.get("rogzitett") or {}
        eg = gorbe.get("egysegek") or {}
        beall = ", ".join(f"{jel(k)} = {_kerek(v)}" + (f" {eg.get(k)}" if eg.get(k) else "") for k, v in rog.items())
        ax.plot(gorbe["x"], gorbe["T"], color=szin, lw=2,
                label="Modell" + (f" ({MODELL_NEV[kod]})" if kod in MODELL_NEV else "") + (f", {beall}" if beall else ""))
    if pontok:
        if pontok.get("T_at"):
            ax.plot(pontok["x"], pontok["T"], "o", ms=5, mfc="none", mec=HALVANY, mew=0.8, ls="none",
                    label="Mért pontok, nyers (más beállításnál)")
            ax.plot(pontok["x"], pontok["T_at"], "o", ms=6, mfc=FEHER, mec=TINTA, mew=1.2, ls="none",
                    label="Mért pontok, a görbe beállítására átszámítva")
        else:
            ax.plot(pontok["x"], pontok["T"], "o", ms=6, mfc=FEHER, mec=TINTA, mew=1.2, ls="none", label="Mért pontok")
    ax.set_xscale("log"); ax.set_yscale("log")
    _log_tengely(ax.xaxis, (1, 1.5, 2, 3, 5, 7)); _log_tengely(ax.yaxis, (1, 2, 5))
    ax.set_xlabel(tengelycim(fo, (gorbe or pontok).get("egyseg", "")) + " (logaritmikus skála)")
    ax.set_ylabel("Éltartam $T$, min\n(logaritmikus skála)")
    _racs(ax); _nyil(ax)
    _lent_jelmagyarazat(fig, ax)
    return fig


def technologiai_ablak(fel, e: Dict, me=None, fajl: Optional[str] = None, cel: str = "K_m", felbontas: int = 260):
    """Két döntési változó síkja (log-log): célfüggvény-szintvonalak, tiltott tartomány, korlátgörbék, burok, pontok,
    optimumok, referencia."""
    _stilus()
    vk = [v for v in fel.muveletelem.valtozok]
    if len(vk) != 2:
        return None
    a, b = vk[0].nev, vk[1].nev
    g, szabad, rog, _ = elokeszit(fel)
    hat = fel.muveletelem.keresesi_hatarok(g, fel.szerszam, fel.gep)
    x0 = _x_opt(e, fel, cel)
    if x0 is None:
        return None

    def tart(k):
        lo, hi = fel.eltartam.doboz.get(k, hat[k])
        return max(hat[k][0], lo / 1.6), min(hat[k][1], hi * 1.6)
    (a1, a2), (b1, b2) = tart(a), tart(b)
    A, B = np.meshgrid(np.geomspace(a1, a2, felbontas), np.geomspace(b1, b2, felbontas))
    ev = ertekel(fel, {a: A, b: B}, g)
    J = np.asarray(ev[cel], float)
    fig, ax = plt.subplots(figsize=(6.3, 5.0))
    ax.set_xscale("log"); ax.set_yscale("log")
    o = e["optimumok"][cel]
    lepcso = (1, 2, 5, 10, 20, 50)
    szintek = [o[cel] * (1 + s / 100) for s in lepcso]
    tilt = (~np.asarray(ev["ok"])).astype(float)
    ax.contourf(A, B, tilt, levels=[0.5, 1.5], colors=[TILTOTT], zorder=1)
    ax.contourf(A, B, tilt, levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=1)
    cs = ax.contour(A, B, J, levels=szintek, colors=HALVANY, linewidths=0.6, zorder=2)
    ax.clabel(cs, fmt={l: f"+{s} %" for l, s in zip(szintek, lepcso)}, fontsize=8, colors=TINTA2)
    jm = []
    knev = fel.muveletelem.korlat_nevek(g) if hasattr(fel.muveletelem, "korlat_nevek") else {}
    egyeb = 0
    for nev, arr in ev["kihasznaltsag"].items():
        arr = np.asarray(arr, float)
        if nev.startswith("doboz") or not (np.nanmin(arr) < 1.0 < np.nanmax(arr)):
            continue
        if nev in KORLAT_EXTRA:
            szin, ls, felirat = KORLAT_EXTRA[nev]
        else:
            if nev in knev:                         # képletes korlát: a felhasználó által adott név (R-terv)
                i, felirat = int(nev.split("_")[1]) - 1, knev[nev]
            else:
                i, felirat = len(knev) + egyeb, nev
                egyeb += 1
            szin, ls = KORLAT_STILUS[i % len(KORLAT_STILUS)]
            felirat = felirat[:1].upper() + felirat[1:]
        vast = 1.3 if nev == "burok" else 1.8
        ax.contour(A, B, arr, levels=[1.0], colors=[szin], linewidths=vast, linestyles=[ls], zorder=4)
        jm.append(Line2D([], [], color=szin, lw=vast, ls=ls, label=felirat))
    if "burok_tav" in ev and "burok" not in ev["kihasznaltsag"]:
        d = np.asarray(ev["burok_tav"], float)
        if np.nanmin(d) < 0 < np.nanmax(d):
            ax.contour(A, B, d, levels=[0.0], colors=[TINTA], linewidths=1.3, linestyles=":", zorder=4)
            jm.append(Line2D([], [], color=TINTA, lw=1.3, ls=":",
                             label="Érvényességi tartomány (a mért pontok konvex burka, csak jelzés)"))
    jm.append(Patch(facecolor=TILTOTT, edgecolor=HALVANY, hatch="////", label="Nem megengedett tartomány"))
    jm.append(Line2D([], [], color=HALVANY, lw=0.6, label="Szintvonalak (többlet az optimumhoz képest)"))
    pj = []
    if me is not None and a in me.tabla and b in me.tabla:
        tt = me.tabla
        for fr, csop in tt.groupby(tt["forras"].map(forras_cimke)):
            mk, nev = _forras_jel(fr, _cimke_sorrend(tt))
            ax.plot(csop[a], csop[b], mk, ms=5.5, mfc=FEHER, mec=TINTA2, mew=1.0, ls="none", zorder=7)
            pj.append(Line2D([], [], marker=mk, ms=5.5, mfc=FEHER, mec=TINTA2, ls="none", label=_pont_felirat(nev)))
    for c, mk, nev in (("K_m", "o", "Költségoptimum"), ("t_m", "D", "Időoptimum")):
        oo = e["optimumok"].get(c)
        if oo:
            ax.plot(oo[a], oo[b], mk, ms=8.5, mfc=TINTA, mec=FEHER, mew=1.5, ls="none", zorder=9)
            pj.append(Line2D([], [], marker=mk, ms=8.5, mfc=TINTA, mec=FEHER, ls="none",
                             label=f"{nev}: {jel(a)} = {szam(oo[a], 0 if oo[a] >= 10 else 3)}, "
                                   f"{jel(b)} = {szam(oo[b], 3)}"))
    if "referencia" in e:
        r = e["referencia"]
        ax.plot(r[a], r[b], "*", ms=12, mfc=FEHER, mec=TINTA, mew=1.1, ls="none", zorder=8)
        pj.append(Line2D([], [], marker="*", ms=12, mfc=FEHER, mec=TINTA, ls="none", label="Jelenlegi beállítás"))
    ax.set_xlim(a1, a2); ax.set_ylim(b1, b2)
    _log_tengely(ax.xaxis, (1, 1.5, 2, 3, 5, 7)); _log_tengely(ax.yaxis, (1, 1.5, 2, 3, 4, 5, 6, 8))
    ax.set_xlabel(tengelycim(a, vk[0].egyseg, vk[0].cimke) + " (logaritmikus skála)")
    ax.set_ylabel(tengelycim(b, vk[1].egyseg, vk[1].cimke) + "\n(logaritmikus skála)")
    _racs(ax); _nyil(ax)
    _lent_jelmagyarazat(fig, ax, pj + jm)
    mentes(fig, fajl)
    return fig


def loo_abra(me, fajl: Optional[str] = None):
    """A modelljelöltek kihagyásos (szimbolikus módban kereszt-validált) hibája, RMSE(ln T): oszlop a modell rögzített
    színével, hibasáv = a standard hiba (S6: súlyozott; K-szoros CV-nél a hajtásokból, X2b; RMSE-re átszámítva
    SE/(2·RMSE)), szürke pontok = a pontonkénti |ln T_mért − ln T_jósolt| (kis minta: az egyedi értékek is – ABRASTILUS
    10. pont). A választott modell vastag fekete kerettel és felirattal."""
    if me is None:
        return None
    _stilus()
    sorok = []
    for j in me.jeloltek:
        s = j.stat()
        if np.isfinite(s["loo_rmse"]):
            sorok.append((j, s))
    if not sorok:
        return None
    fig, ax = plt.subplots(figsize=(6.3, 0.9 + 0.72 * len(sorok)))
    y = np.arange(len(sorok))[::-1]
    xmax = 0.0
    cimkek = []
    rng = np.random.default_rng(0)
    for yy, (j, s) in zip(y, sorok):
        val = j.kod == me.valasztott
        r = s["loo_rmse"]
        se = s["loo_mse_se"] / (2 * max(r, 1e-12)) if np.isfinite(s.get("loo_mse_se", np.nan)) else None
        ax.barh(yy, r, height=0.55, color=MODELL_SZIN.get(j.kod, HALVANY), alpha=0.85,
                edgecolor=TINTA if val else "none", linewidth=1.8 if val else 0, zorder=2)
        if se is not None:
            ax.errorbar(r, yy, xerr=se, fmt="none", ecolor=TINTA, elinewidth=1.0, capsize=3, zorder=4)
        e = np.abs(j.loo[np.isfinite(j.loo)]) if j.loo is not None else np.array([])
        if len(e):
            ax.plot(e, yy + rng.uniform(-0.16, 0.16, len(e)), "o", ms=2.6, mfc=TINTA2, mec="none", alpha=0.6, zorder=3)
            xmax = max(xmax, float(e.max()))
        xmax = max(xmax, r + (se or 0))
        cimkek.append(_nagy(MODELL_NEV.get(j.kod, j.nev)) + (" (választott)" if val else "") +
                      f"\nRMSE {szam(r, 3)}; átlag {szam(s['loo_atlag_pct'], 1)} %")
    ax.set_yticks(y); ax.set_yticklabels(cimkek, fontsize=8.5)
    for t, (j, _) in zip(ax.get_yticklabels(), sorok):
        if j.kod == me.valasztott:
            t.set_fontweight("bold")
    ax.set_xlim(0, xmax * 1.08)
    _vesszo(ax.xaxis)
    szim = bool(getattr(me, "szimbolikus", None))
    ax.set_xlabel(("Kereszt-validált" if szim else "Kihagyásos") + " hiba, RMSE(ln $T$)")
    _racs(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.plot(1, 0, ">", color=TINTA, ms=4, transform=ax.transAxes, clip_on=False)
    fig.tight_layout()
    mentes(fig, fajl)
    return fig


def szimbolikus_front_abra(me, fajl: Optional[str] = None):
    """Javaslat 4 (2026-11-12): a szimbolikus regresszió bonyolultság–hiba görbéje (Pareto-front; vö. Cranmer 2023, PySR,
    10. és 14–15. o.; La Cava et al. 2021, 9. o. 2. ábra). Vízszintesen a képlet mérete, függőlegesen a hiba: a betanító
    pontokon mért hiba a mérettel csökken (túlillesztés), a kereszt-validált hiba egy ponton túl nem javul. Szaggatott vonal:
    az egy-standard-hiba határ; a választott méret kiemelve. Csak modellválasztási segédábra (a célfüggvényekre nincs
    Pareto-front – 1. szakasz döntése)."""
    sz = getattr(me, "szimbolikus", None) if me is not None else None
    if not sz or not sz.get("hiba_gorbe"):
        return None
    _stilus()
    g = {int(k): v for k, v in sz["hiba_gorbe"].items()}
    s = np.array(sorted(g))
    mse = np.array([g[k][0] for k in s])
    se = np.array([g[k][1] for k in s])
    rmse = np.sqrt(mse)
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    tan = sorted((j["meret"], j["tanito_rmse"]) for j in sz["jeloltek"] if j.get("tanito_rmse") is not None)
    if tan:
        ax.plot([a for a, _ in tan], [b for _, b in tan], "s--", color=NARANCS, lw=1.4, ms=4,
                label="Hiba a betanító pontokon")
    ax.errorbar(s, rmse, yerr=se / (2 * np.maximum(rmse, 1e-12)), fmt="o-", color=KEK, lw=1.8, ms=5, capsize=2,
                label=f"Kereszt-validált hiba ({sz['hajtas']}-szörös; hibasáv: standard hiba)")
    i = int(np.argmin(mse))
    ax.axhline(np.sqrt(mse[i] + se[i]), color=TINTA2, lw=1, ls=":", label="Egy-standard-hiba határ")
    sv = int(sz["meret"])
    if sv in g:
        ax.plot([sv], [np.sqrt(g[sv][0])], "o", ms=11, mfc="none", mec=TINTA, mew=1.8, label=f"Választott méret ({sv})")
    ax.set_xlabel("A képlet mérete (a kifejezésfa csomópontjainak száma)")
    ax.set_ylabel("Hiba, RMSE(ln $T$)")
    ax.set_ylim(bottom=0)
    _vesszo(ax.yaxis)
    _racs(ax); _nyil(ax)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    mentes(fig, fajl)
    return fig


def mind(fel, e, me, mappa) -> List[str]:
    Path(mappa).mkdir(parents=True, exist_ok=True)
    ki = []
    for nev, fv in (("eltartam", eltartam_abra), ("ablak", technologiai_ablak), ("loo", loo_abra),
                    ("szimbolikus_front", szimbolikus_front_abra)):
        fig = fv(fel, e, me, str(Path(mappa) / nev)) if nev in ("eltartam", "ablak") else fv(me, str(Path(mappa) / nev))
        if fig is not None:
            plt.close(fig)
            ki.append(str(Path(mappa) / f"{nev}.png"))
    return ki
