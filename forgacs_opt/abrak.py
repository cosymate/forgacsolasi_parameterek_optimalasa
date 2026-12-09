"""Ábrák a dolgozathoz: a GA konvergencia-görbéje és a technológiai ablak (vc–f sík).

Statikus, nyomtatható ábrák (PNG + PDF). Színkezelés: minden korlát rögzített színt kap
(a szín a korláthoz tartozik, nem a sorszámához); a feliratok tintaszínűek; a nem megengedett
tartomány satírozott is, hogy fekete-fehér nyomtatásban is olvasható legyen.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from .folyamat import ertekel, keresesi_hatarok

# --- tinták és felületek (referenciapaletta, világos mód) ------------------
FELULET = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA2 = "#52514e"
HALVANY = "#898781"
RACS = "#e1e0d9"
TENGELY = "#c3c2b7"

# --- korlátok rögzített színe (a kategória-paletta sorrendjében; az első három
#     minden párosításban színtévesztő-biztos, ezért a leggyakoribb korlátok kapják)
KORLAT = {
    "teljesitmeny":       ("#2a78d6", "teljesítmény (P ≤ η·P_max)"),
    "Ra":                 ("#eb6834", "érdesség (Ra ≤ Ra_max)"),
    "n_max":              ("#1baf7a", "fordulatszám (n ≤ n_max)"),
    "n_min":              ("#1baf7a", "fordulatszám (n ≥ n_min)"),
    "nyomatek":           ("#eda100", "nyomaték (M ≤ M_max)"),
    "ero":                ("#e87ba4", "forgácsolóerő (Fc ≤ F_max)"),
    "forgacstores_felso": ("#008300", "forgácstörési ablak (felső)"),
    "forgacstores_also":  ("#008300", "forgácstörési ablak (alsó)"),
    "f_max":              ("#4a3aa7", "gép munkaelőtolása (f ≤ f_max)"),
    "f_min":              ("#4a3aa7", "gép munkaelőtolása (f ≥ f_min)"),
    "vf_max":             ("#4a3aa7", "előtolási sebesség (f·n ≤ v_f,max)"),
    "T_min":              ("#e34948", "legkisebb éltartam (T ≥ T_min)"),
    "T_max":              ("#e34948", "legnagyobb éltartam (T ≤ T_max)"),
}
SOROZAT = "#2a78d6"

CEL_NEV = {"K": ("darabköltség", "Ft/db"), "t_d": ("darabidő", "min/db")}


def _stilus():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
        "axes.edgecolor": TENGELY, "axes.labelcolor": TINTA2, "axes.linewidth": 0.8,
        "xtick.color": HALVANY, "ytick.color": HALVANY, "xtick.labelcolor": TINTA2, "ytick.labelcolor": TINTA2,
        "axes.facecolor": FELULET, "figure.facecolor": FELULET, "savefig.facecolor": FELULET,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8, "hatch.color": TENGELY, "hatch.linewidth": 0.6,
    })


def szam(x, tizedes=None):
    """Magyar számformátum: tizedesvessző."""
    if tizedes is None:
        s = f"{x:g}"
    else:
        s = f"{x:.{tizedes}f}"
    return s.replace(".", ",")


def _log_tengely(tengely, ertekek=(1, 1.5, 2, 3, 5, 7)):
    tengely.set_major_locator(LogLocator(base=10, subs=ertekek))
    tengely.set_major_formatter(FuncFormatter(lambda v, _: szam(float(f"{v:.3g}"))))
    tengely.set_minor_formatter(NullFormatter())


def mentes(fig, fajl: Optional[str]):
    if fajl:
        Path(fajl).parent.mkdir(parents=True, exist_ok=True)
        for kit in (".png", ".pdf"):
            fig.savefig(Path(fajl).with_suffix(kit), dpi=300, bbox_inches="tight")


# --------------------------------------------------------------------------
# Konvergencia-görbe
# --------------------------------------------------------------------------
def konvergencia_abra(futasok: List[dict], referencia: float, cel: str = "K", cim: str = "",
                      fajl: Optional[str] = None, referencia_nev: str = "a rácsoptimumtól"):
    """A legjobb megengedett célfüggvényérték eltérése a referenciától (%), generációnként.
    futasok: GA-eredmények (`konvergencia` mezővel), pl. különböző seedekkel.
    Vékony vonal: egy-egy futás; vastag vonal: a futások mediánja."""
    _stilus()
    hossz = max(len(f["konvergencia"]["legjobb"]) for f in futasok)
    M = np.full((len(futasok), hossz), np.nan)
    for i, f in enumerate(futasok):
        y = np.array(f["konvergencia"]["legjobb"], dtype=float)
        y = 100.0 * (y - referencia) / referencia
        M[i, :len(y)] = y
        M[i, len(y):] = y[-1]          # leállás után a végső érték marad
    M = np.clip(M, 1e-6, None)         # log-skála; a rácsnál jobb (negatív) eltérés a padlóra kerül

    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    g = np.arange(hossz)
    tobb_futas = len(futasok) > 1
    if tobb_futas:
        for sor in M:
            ax.plot(g, sor, color=SOROZAT, alpha=0.18, lw=0.8)
    median = np.nanmedian(M, axis=0)
    ax.plot(g, median, color=SOROZAT, lw=2.0)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: szam(v) if v >= 1e-3 else f"$10^{{{int(round(np.log10(v)))}}}$"))
    ax.grid(True, which="major", axis="y", color=RACS, lw=0.6)
    ax.set_xlabel("generáció")
    nev, egyseg = CEL_NEV[cel]
    ax.set_ylabel(f"{nev} eltérése {referencia_nev} (%)")
    ax.set_xlim(0, hossz - 1)
    # közvetlen feliratok (egy futásnál egyetlen sorozat: nincs jelmagyarázat, a tengelycím nevezi meg)
    if tobb_futas:
        i = int(0.55 * (hossz - 1))
        ax.annotate(f"medián ({len(futasok)} futás)", (g[i], median[i]), xytext=(6, 8), textcoords="offset points",
                    color=TINTA, fontsize=8)
        ax.legend(handles=[Line2D([], [], color=SOROZAT, lw=2.0, label="medián"),
                           Line2D([], [], color=SOROZAT, lw=0.8, alpha=0.4, label="egyes futások (seed)")],
                  loc="upper right")
    if cim:
        ax.set_title(cim, loc="left", color=TINTA, fontsize=10)
    fig.tight_layout()
    mentes(fig, fajl)
    return fig


# --------------------------------------------------------------------------
# Tornádóábra (érzékenységvizsgálat)
# --------------------------------------------------------------------------
CSOKKENTVE, NOVELVE = "#2a78d6", "#eb6834"


def tornado_abra(tablak: Dict[str, "object"], cim: str = "", fajl: Optional[str] = None):
    """tablak: {'K': tornado-tábla, 't_d': tornado-tábla} (forgacs_opt.erzekenyseg.tornado kimenete).
    Sorok: a két célfüggvény optimuma; oszlopok: a célfüggvény-optimum és a vc-optimum változása (%).
    Kitöltött oszlop: kisebb változtatás (±20 %, ±7°, ±5°, ×1,5); körvonalas: nagyobb (±50 %, ToolGuide-szint, ×2).
    Kék: a feltételezés csökkentve, narancs: növelve. ×: nincs megengedett megoldás."""
    _stilus()
    celok = [c for c in ("K", "t_d") if c in tablak]
    # a tényezők sorrendje: a költségoptimumra gyakorolt legnagyobb hatás szerint
    elso = tablak[celok[0]]
    rang = (elso.assign(h=elso["d_cel_pct"].abs().fillna(np.inf)).groupby("tenyezo")["h"].max()
            .sort_values().index.tolist())
    fig, axes = plt.subplots(len(celok), 2, figsize=(8.6, 1.0 + 0.62 * len(rang) * len(celok)), squeeze=False,
                             sharey=True)
    for i, cel in enumerate(celok):
        t = tablak[cel]
        for j, (oszlop, cimke) in enumerate((("d_cel_pct", f"{CEL_NEV[cel][0]}-optimum változása (%)"),
                                             ("d_vc_pct", "vc-optimum változása (%)"))):
            ax = axes[i][j]
            for y, tenyezo in enumerate(rang):
                sorok = t[t["tenyezo"] == tenyezo].reset_index(drop=True)
                n = len(sorok)
                ertekek = sorok[oszlop].abs() if oszlop in sorok else None
                if ertekek is not None and sorok.get("megengedett", True).all() and (ertekek < 0.05).all():
                    ax.annotate("nincs hatás", (0, y), xytext=(4, 0), textcoords="offset points", va="center",
                                fontsize=7, color=HALVANY)
                    continue
                for k, s in sorok.iterrows():
                    yy = y + (k - (n - 1) / 2) * (0.8 / max(n, 1))
                    szin = CSOKKENTVE if s["irany"] < 0 else NOVELVE
                    if not s.get("megengedett", True) or pd_isna(s.get(oszlop)):
                        ax.plot(0, yy, "x", color=TINTA2, ms=5)
                        ax.annotate(f"{s['szint']}: nincs megoldás", (0, yy), xytext=(5, 0), textcoords="offset points",
                                    va="center", fontsize=6.5, color=TINTA2)
                        continue
                    ax.barh(yy, s[oszlop], height=0.8 / max(n, 1) * 0.85, color=FELULET if s["nagy"] else szin,
                            edgecolor=szin, linewidth=1.2)
                    if abs(s[oszlop]) >= 0.05:
                        ax.annotate(s["szint"], (s[oszlop], yy), xytext=(3 if s[oszlop] >= 0 else -3, 0),
                                    textcoords="offset points", ha="left" if s[oszlop] >= 0 else "right",
                                    va="center", fontsize=6.5, color=TINTA2)
            ax.axvline(0, color=TENGELY, lw=0.8)
            ax.set_ylim(-0.7, len(rang) - 0.3)
            ax.grid(True, axis="x", color=RACS, lw=0.6)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: szam(round(v, 1))))
            ax.margins(x=0.25)
            if i == len(celok) - 1:
                ax.set_xlabel(cimke.replace(f"{CEL_NEV[cel][0]}-optimum", "célfüggvény-optimum"))
            ax.set_title(f"{CEL_NEV[cel][0].capitalize()}-optimum – {cimke.split(' változása')[0].split('-')[0] if j == 0 else 'vc'}",
                         loc="left", fontsize=9, color=TINTA)
        axes[i][0].set_yticks(range(len(rang)))
        axes[i][0].set_yticklabels(rang)
    fig.legend(handles=[Patch(facecolor=CSOKKENTVE, edgecolor=CSOKKENTVE, label="csökkentve"),
                        Patch(facecolor=NOVELVE, edgecolor=NOVELVE, label="növelve"),
                        Patch(facecolor=FELULET, edgecolor=TINTA2, label="nagyobb változtatás (körvonal)"),
                        Line2D([], [], marker="x", ls="none", color=TINTA2, label="nincs megengedett megoldás")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    if cim:
        fig.suptitle(cim, x=0.01, ha="left", color=TINTA, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    mentes(fig, fajl)
    return fig


def pd_isna(x):
    try:
        return x is None or bool(np.isnan(x))
    except TypeError:
        return False


# --------------------------------------------------------------------------
# Technológiai ablak
# --------------------------------------------------------------------------
def technologiai_ablak(feladat, szerszam, gep, gazd, cel: str = "K", optimumok: Optional[Dict[str, dict]] = None,
                       referenciak: Iterable[dict] = (), cim: str = "", fajl: Optional[str] = None,
                       felbontas: int = 320, szintek=(1, 2, 5, 10, 20, 50), tovabbi_pontok: Iterable = ()):
    """A vc–f sík (log-log) a korlátgörbékkel, a nem megengedett tartománnyal, a modell érvényességi
    tartományával, a célfüggvény szintvonalaival (az optimumhoz képest +%-ban) és az optimum(ok)kal.
    optimumok: {'költség-optimum': eredmény, ...}; referenciak: a referencia.py pontjai;
    tovabbi_pontok: [(név, eredmény), ...] – a portfólió többi megoldójának pontjai, halványan (B8)."""
    _stilus()
    optimumok = optimumok or {}
    # az éltartam-modell érvényességi tartománya a vc–f síkon (Coldingnál a vc–he tartomány képe az adott ap-nél)
    tv1, tv2, tf1, tf2 = szerszam.eltartam.ervenyes_doboz(feladat.ap)
    vc_lo, vc_hi, f_lo, f_hi = keresesi_hatarok(replace(feladat, tartomanyon_belul=False), szerszam, gep)
    # ábrázolt terület: az érvényességi tartomány kb. másfélszerese, a gép határain belül
    v1 = max(vc_lo, (tv1 or vc_lo) / 1.5); v2 = min(vc_hi, (tv2 or vc_hi) * 1.5)
    f1 = max(f_lo, (tf1 or f_lo) / 1.5); f2 = min(f_hi, (tf2 or f_hi) * 1.5)
    V, F = np.meshgrid(np.geomspace(v1, v2, felbontas), np.geomspace(f1, f2, felbontas))
    e = ertekel(V, F, feladat, szerszam, gep, gazd)
    J = e[cel]

    fig, ax = plt.subplots(figsize=(6.3, 5.4))
    ax.set_xscale("log"); ax.set_yscale("log")

    # célfüggvény szintvonalai az optimumhoz képest (+%)
    jelolt = [o[cel] for o in optimumok.values() if o and o.get("cel") == cel]
    if jelolt:
        J_opt = min(jelolt)
    else:   # rögzített f-nél (egyszerű Taylor) a rácsnak lehet, hogy egyetlen megengedett pontja sincs
        J_opt = np.nanmin(J[e["ok"]]) if e["ok"].any() else np.nanmin(J)
    lv = [J_opt * (1 + s / 100) for s in szintek]
    cs = ax.contour(V, F, J, levels=lv, colors=HALVANY, linewidths=0.6, zorder=1)
    ax.clabel(cs, fmt={l: f"+{s}%" for l, s in zip(lv, szintek)}, fontsize=7, colors=TINTA2, inline_spacing=2)

    # nem megengedett tartomány: halvány kitöltés + satírozás
    ax.contourf(V, F, (~e["ok"]).astype(float), levels=[0.5, 1.5], colors=[RACS], alpha=0.55, zorder=2)
    ax.contourf(V, F, (~e["ok"]).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=2)

    # korlátgörbék (kihasználtság = 1)
    jelmagyarazat = []
    for nev, arr in e["kihasznaltsag"].items():
        if nev == "burok":                       # külön rajzolva (lent), akár korlát, akár csak jelzés
            continue
        arr = np.broadcast_to(arr, V.shape)
        if not (np.nanmin(arr) < 1.0 < np.nanmax(arr)):
            continue
        szin, felirat = KORLAT.get(nev, (TINTA2, nev))
        c = ax.contour(V, F, arr, levels=[1.0], colors=[szin], linewidths=2.0, zorder=4)
        ax.clabel(c, fmt={1.0: nev.replace("teljesitmeny", "P").replace("_", " ")}, fontsize=7, colors=TINTA2)
        jelmagyarazat.append(Line2D([], [], color=szin, lw=2.0, label=felirat))

    # érvényességi tartomány
    if None not in (tv1, tv2, tf1, tf2) and tf2 >= tf1:
        ax.add_patch(Rectangle((tv1, tf1), tv2 - tv1, tf2 - tf1, fill=False, ec=TINTA, lw=1.2, ls=(0, (5, 3)), zorder=5))
        felirat = {"colding": f"Colding-tartomány (vc–he, ap = {szam(feladat.ap)} mm-nél)",
                   "taylor_egyszeru": "egyszerű Taylor: csak vc változik (f rögzített)"}.get(
            getattr(szerszam.eltartam, "tipus", ""), "modell érvényességi tartománya")
        jelmagyarazat.append(Line2D([], [], color=TINTA, lw=1.2, ls=(0, (5, 3)), label=felirat))
    # a mérési pontok log-térbeli konvex burkának metszete az adott ap-nél (B2)
    if "burok_tav" in e and np.nanmin(e["burok_tav"]) < 0 < np.nanmax(e["burok_tav"]):
        ax.contour(V, F, e["burok_tav"], levels=[0.0], colors=[TINTA], linewidths=1.4, linestyles=":", zorder=5)
        korlat = "keresési tér" if "burok" in e["kihasznaltsag"] else "csak jelzés"
        jelmagyarazat.append(Line2D([], [], color=TINTA, lw=1.4, ls=":",
                                    label=f"mérési pontok konvex burka ({korlat}, ap = {szam(feladat.ap)} mm)"))
    jelmagyarazat.append(Patch(facecolor=RACS, edgecolor=TENGELY, hatch="////", label="nem megengedett"))

    # referenciapontok és optimumok – a jelmagyarázatban azonosítva (jelalak + érték), hogy a
    # közeli vagy egybeeső pontok feliratai ne ütközzenek
    pont_jelek = []
    ertek = lambda o: (f"vc = {szam(o['vc'], 0)} m/min, f = {szam(o['f'], 3)} mm/ford"
                       + (" – burkon kívül (extrapolált)" if o.get("burkon_belul") is False else ""))
    # egybeeső optimumok (1%-on belül) közös jelet és feliratot kapnak
    pontok = []
    for nev, o in optimumok.items():
        if not o:
            continue
        for p in pontok:
            if abs(o["vc"] / p[1]["vc"] - 1) < 0.01 and abs(o["f"] / p[1]["f"] - 1) < 0.01:
                p[0].append(nev)
                break
        else:
            pontok.append(([nev], o))
    for (nevek, o), jel in zip(pontok, ["o", "D"]):
        stilus = dict(marker=jel, ms=9, mfc=TINTA, mec=FELULET, mew=2.0, ls="none")
        ax.plot(o["vc"], o["f"], zorder=9, **stilus)
        pont_jelek.append(Line2D([], [], label=f"{' = '.join(nevek)}: {ertek(o)}", **stilus))
    tovabbi = [(n, o) for n, o in tovabbi_pontok if o]
    for nev, o in tovabbi:
        ax.plot(o["vc"], o["f"], marker="o", ms=5, mfc="none", mec=TINTA2, mew=1.0, alpha=0.6, ls="none", zorder=7)
    if tovabbi:
        pont_jelek.append(Line2D([], [], marker="o", ms=5, mfc="none", mec=TINTA2, alpha=0.6, ls="none",
                                 label="többi megoldó: " + ", ".join(n for n, _ in tovabbi)))
    for r, jel in zip([r for r in referenciak if r], ["s", "^", "v", "P"]):
        stilus = dict(marker=jel, ms=7, mfc=FELULET, mec=TINTA2, mew=1.4, ls="none")
        ax.plot(r["vc"], r["f"], zorder=8, **stilus)
        pont_jelek.append(Line2D([], [], label=f"{r['nev']} (referencia): {ertek(r)}", **stilus))

    ax.set_xlim(v1, v2); ax.set_ylim(f1, f2)
    _log_tengely(ax.xaxis, (1, 1.5, 2, 3, 5, 7)); _log_tengely(ax.yaxis, (1, 1.5, 2, 3, 4, 5, 6, 8))
    ax.set_xlabel("vágósebesség vc (m/min)")
    ax.set_ylabel("előtolás f (mm/ford)")
    nev_c, egyseg = CEL_NEV[cel]
    # két jelmagyarázat-blokk az ábra alatt: felül a pontok (értékkel), alatta a vonalak és felületek
    pont_lgd = ax.legend(handles=pont_jelek, loc="upper left", bbox_to_anchor=(0.0, -0.11), ncol=1)
    ax.add_artist(pont_lgd)
    ax.legend(handles=jelmagyarazat + [Line2D([], [], color=HALVANY, lw=0.6, label=f"{nev_c} szintvonalai (+% az optimumhoz)")],
              loc="upper left", bbox_to_anchor=(0.0, -0.14 - 0.056 * len(pont_jelek)), ncol=2)
    if cim:
        ax.set_title(cim, loc="left", color=TINTA, fontsize=10)
    fig.tight_layout()
    mentes(fig, fajl)
    return fig
