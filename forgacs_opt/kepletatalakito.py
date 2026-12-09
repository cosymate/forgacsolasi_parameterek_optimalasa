"""Képlet-átalakító a képletszerkesztőhöz (E-terv E.7, 1. fázis): három bemeneti formátum → program-alak.

    (a) program-alak:   T = 1.2e9 * vc^-4.5 * f^-2.7          (tizedesvessző is)
    (b) LaTeX:          T=\\frac{C_v^{1/m}}{v_c^{1/m} f^{y_v/m}}   (pl. Wordből: Egyenlet → LaTeX formátum, másolás)
    (c) Word lineáris (UnicodeMath) alapesetei:  T=C_v^(1/m)/(v_c^(1/m) f^(y_v/m)),  √(x),  x_(ab),  a⋅b
A felismerés automatikus. Az eredmény CSAK karakterlánc – a kiértékelés továbbra is a biztonságos értelmezőn
(kepletertelmezo.Keplet) megy át, eval nélkül. A sympy LaTeX-elemzője antlr4-et igényelne; ez a kis átalakító a
mérnöki képletek szokásos elemeit kezeli: \\frac, \\sqrt (n-edik gyök is), ^{…}, _{…} (az alsó index a név része: v_c),
\\cdot, \\times, \\left( \\right), \\exp, \\ln, \\log, \\pi, görög betűk, valamint az IMPLICIT SZORZÁST (v_c f → v_c*f).

További segédek: szimbólumok felsorolása, javasolt hozzárendelés a program változóihoz (v_c → vc, a_p → ap), helyettesítés
(szimbólum → változó vagy szám) és szedett előnézet (program-alak → LaTeX, a felület st.latex-éhez).
"""
from __future__ import annotations

import ast
import re
from typing import Dict, Iterable, List, Optional, Tuple

from .kepletertelmezo import ALLANDOK, FUGGVENYEK, KepletHiba, _elokeszit, szintaktikai_uzenet

GOROG = ("alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "kappa", "lambda", "mu",
         "nu", "xi", "rho", "sigma", "tau", "phi", "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda",
         "Sigma", "Phi", "Psi", "Omega")
_TOKEN = re.compile(r"\s+|\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*|\*\*|[-+*/(),=]|.")


def felismer(szoveg: str) -> str:
    """'latex' | 'unicodemath' | 'program'."""
    if "\\" in szoveg:
        return "latex"
    if any(c in szoveg for c in "√∛〖〗⋅∙▒ⅇπ×·") or re.search(r"[A-Za-z0-9]_\(", szoveg):
        return "unicodemath"
    return "program"


# ---------------------------------------------------------------------- LaTeX
def _csoport(s: str, i: int) -> Tuple[str, int]:
    """Egy LaTeX-argumentum az i. pozíciótól: {…} tartalma, \\parancs, vagy egyetlen karakter."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        raise KepletHiba("Hiányos LaTeX-képlet (hiányzó argumentum a végén).")
    if s[i] == "{":
        mely, j = 0, i
        while j < len(s):
            mely += {"{": 1, "}": -1}.get(s[j], 0)
            if mely == 0:
                return s[i + 1:j], j + 1
            j += 1
        raise KepletHiba("Hiányzó záró kapcsos zárójel a LaTeX-képletben.")
    if s[i] == "\\":
        m = re.match(r"\\[A-Za-z]+", s[i:])
        if m:
            return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def _lx(s: str) -> str:
    ki, i = [], 0
    while i < len(s):
        if s.startswith("\\frac", i):
            a, i = _csoport(s, i + 5)
            b, i = _csoport(s, i)
            ki.append(f"(({_lx(a)})/({_lx(b)}))")
        elif s.startswith("\\sqrt", i):
            i += 5
            n = None
            if i < len(s) and s[i] == "[":
                j = s.index("]", i)
                n, i = s[i + 1:j], j + 1
            a, i = _csoport(s, i)
            ki.append(f"sqrt({_lx(a)})" if n is None else f"(({_lx(a)})**(1/({_lx(n)})))")
        elif s[i] == "^":
            a, i = _csoport(s, i + 1)
            ki.append(f"**({_lx(a)})")
        elif s[i] == "_":
            a, i = _csoport(s, i + 1)
            ki.append("_" + re.sub(r"[^A-Za-z0-9]", "", _lx(a).replace("\\", "")))
        elif s[i] == "{":
            a, i = _csoport(s, i)
            ki.append(f"({_lx(a)})")
        else:
            ki.append(s[i])
            i += 1
    return "".join(ki)


def latexbol(s: str) -> str:
    s = s.strip().strip("$")
    for a, b in ((r"\left", ""), (r"\right", ""), (r"\dfrac", r"\frac"), (r"\tfrac", r"\frac"), ("{,}", "."),
                 (r"\cdot", "*"), (r"\times", "*"), (r"\div", "/"), (r"\,", " "), (r"\;", " "), (r"\!", ""),
                 (r"\ ", " "), (r"\mathrm", ""), (r"\text", ""), (r"\operatorname", ""), (r"\mathit", "")):
        s = s.replace(a, b)
    s = _lx(s)
    s = re.sub(r"\\(exp|ln|log|sqrt|pi|sin|cos|tan|arcsin|arccos|arctan)\b", r" \1 ", s)
    s = re.sub(r"\barc(sin|cos|tan)\b", r"a\1", s)                   # \arcsin → asin (a program függvényneve)          # szóközzel: „b\ln v” ne olvadjon „bln”-né
    s = re.sub(r"\\(" + "|".join(GOROG) + r")\b", r" \1 ", s)
    if "\\" in s:
        m = re.search(r"\\[A-Za-z]+", s)
        parancs = m.group(0) if m else "\\"
        raise KepletHiba(f"Nem kezelt LaTeX-parancs: {parancs} – írja át program-alakra.")
    return s


# ---------------------------------------------------------------------- Word lineáris (UnicodeMath)
def unicodemathbol(s: str) -> str:
    for a, b in (("√(", "sqrt("), ("〖", "("), ("〗", ")"), ("⋅", "*"), ("∙", "*"), ("·", "*"), ("×", "*"), ("−", "-"),
                 ("π", "pi"), ("ⅇ", "e"), ("▒", "")):
        s = s.replace(a, b)
    s = re.sub(r"_\(([A-Za-z0-9]+)\)", r"_\1", s)            # x_(ab) → x_ab (alsó index a név része)
    return s.replace("^", "**")


# ---------------------------------------------------------------------- implicit szorzás
def implicit_szorzas(s: str) -> str:
    """Tokenekre bont, és * jelet tesz két egymás melletti operandus közé (2x, v_c f, )( , a(b+c)); a függvénynév és
    a nyitó zárójel közé nem. Zárójel nélküli függvényargumentum (\\ln T → ln T) zárójelbe kerül."""
    tok = [t for t in _TOKEN.findall(s.replace("^", "**")) if not t.isspace()]
    ki: List[str] = []
    i = 0
    veg = lambda t: t == ")" or re.match(r"[\d.]", t) or (re.match(r"[A-Za-z_]", t) and t not in FUGGVENYEK)
    kezd = lambda t: t == "(" or re.match(r"[\d.A-Za-z_]", t)
    while i < len(tok):
        t = tok[i]
        if ki and veg(ki[-1]) and kezd(t):
            ki.append("*")
        if t in FUGGVENYEK and i + 1 < len(tok) and tok[i + 1] != "(" and re.match(r"[\d.A-Za-z_]", tok[i + 1]):
            ki.append(f"{t}({tok[i + 1]})")
            i += 2
            continue
        ki.append(t)
        i += 1
    s = "".join(ki)
    return s.replace("*-", "* -").replace("=", " = ")


def atalakit(szoveg: str) -> Tuple[str, str]:
    """(program-alak, felismert formátum)."""
    fm = felismer(szoveg)
    s = latexbol(szoveg) if fm == "latex" else unicodemathbol(szoveg) if fm == "unicodemath" else szoveg
    return implicit_szorzas(s).strip(), fm


# ---------------------------------------------------------------------- szimbólumok és helyettesítés
def _fa(kifejezes: str):
    bal, s = _elokeszit(kifejezes)
    try:
        return bal, ast.parse(s, mode="eval").body
    except SyntaxError as hiba:
        raise KepletHiba(szintaktikai_uzenet(hiba)) from None


def szimbolumok(kifejezes: str) -> List[str]:
    """A képletben szereplő nevek (függvények és a pi, e állandó nélkül), előfordulási sorrendben."""
    _, fa = _fa(kifejezes)
    fv = {id(n.func) for n in ast.walk(fa) if isinstance(n, ast.Call)}
    ki = []
    for n in sorted((n for n in ast.walk(fa) if isinstance(n, ast.Name)), key=lambda n: n.col_offset):
        if isinstance(n, ast.Name) and id(n) not in fv and n.id not in ALLANDOK and n.id not in ki:
            ki.append(n.id)
    return ki


def javasolt_hozzarendeles(szimb: Iterable[str], valtozok: Iterable[str]) -> Dict[str, str]:
    """Szimbólum → program-változó, ha egyezik vagy az aláhúzás elhagyásával egyezik (v_c → vc, a_p → ap, f_z → fz)."""
    valtozok = list(valtozok)
    ki = {}
    for s in szimb:
        if s in valtozok:
            ki[s] = s
        elif s.replace("_", "") in valtozok:
            ki[s] = s.replace("_", "")
    return ki


class _Csere(ast.NodeTransformer):
    def __init__(self, nevek: Dict[str, str], szamok: Dict[str, float]):
        self.nevek, self.szamok = nevek, szamok

    def visit_Name(self, n):
        if n.id in self.szamok:
            return ast.copy_location(ast.Constant(float(self.szamok[n.id])), n)
        if n.id in self.nevek:
            return ast.copy_location(ast.Name(self.nevek[n.id], ast.Load()), n)
        return n


def helyettesit(kifejezes: str, nevek: Optional[Dict[str, str]] = None, szamok: Optional[Dict[str, float]] = None) -> str:
    """A szimbólumok cseréje program-változóra (nevek) vagy számra (szamok); a bal oldal („T =”) megmarad."""
    bal, fa = _fa(kifejezes)
    fa = ast.fix_missing_locations(_Csere(nevek or {}, szamok or {}).visit(fa))
    jobb = ast.unparse(fa)
    return f"{bal} = {jobb}" if bal else jobb


ALLANDO = "#állandó"          # a hozzárendelésben: a szimbólum szám (állandó), nem változó


def feldolgoz(eredeti: Optional[str], valtozok: Iterable[str], nevek: Optional[Dict[str, str]] = None,
              szamok: Optional[Dict[str, float]] = None) -> Dict:
    """A képletszerkesztő teljes feldolgozása (Streamlit nélkül, a kötelezőség-logika is ezt hívja).
    nevek: szimbólum → program-változó (a felhasználó választása; üresen a javasolt), szamok: szimbólum → állandó értéke.
    Visszaad: {ures, formatum, program (átalakított), szimbolumok, nevek (érvényes hozzárendelés), hianyzo (hozzá nem
    rendelt szimbólumok), vegleges (helyettesített, ellenőrzött program-alak vagy None), hiba}."""
    from .kepletertelmezo import Keplet
    valtozok = tuple(valtozok)
    ki = {"ures": not (eredeti or "").strip(), "formatum": None, "program": None, "szimbolumok": [], "nevek": {},
          "hianyzo": [], "vegleges": None, "hiba": None}
    if ki["ures"]:
        return ki
    try:
        ki["program"], ki["formatum"] = atalakit(eredeti)
        ki["szimbolumok"] = szimbolumok(ki["program"])
        Keplet(ki["program"], ki["szimbolumok"])          # szerkezeti ellenőrzés már a hozzárendelés előtt (fehérlista)
    except (KepletHiba, ValueError) as hiba:
        ki["hiba"] = str(hiba)
        return ki
    nev = javasolt_hozzarendeles(ki["szimbolumok"], valtozok)
    for s, v in (nevek or {}).items():
        if s in ki["szimbolumok"]:
            if v in valtozok:
                nev[s] = v
            elif v == ALLANDO:
                nev.pop(s, None)
    szam = {s: float(v) for s, v in (szamok or {}).items() if s in ki["szimbolumok"] and v is not None and s not in nev}
    ki["nevek"] = nev
    ki["hianyzo"] = [s for s in ki["szimbolumok"] if s not in nev and s not in szam]
    if ki["hianyzo"]:
        return ki
    try:
        v = helyettesit(ki["program"], {s: n for s, n in nev.items() if s != n}, szam)
        Keplet(v, valtozok)
        ki["vegleges"] = v
    except (KepletHiba, ValueError) as hiba:
        ki["hiba"] = str(hiba)
    return ki


# ---------------------------------------------------------------------- szedett előnézet
_PREC = {ast.Add: 1, ast.Sub: 1, ast.Mult: 2, ast.Div: 2, ast.Pow: 4}


def _szam_tex(v: float) -> str:
    s = f"{v:.6g}"
    if "e" in s:
        m, k = s.split("e")
        s = f"{m} \\cdot 10^{{{int(k)}}}"
    return s.replace(".", "{,}")


def _nev_tex(n: str) -> str:
    if n == "pi":
        return r"\pi"
    if n in GOROG:
        return "\\" + n
    if "_" in n:
        a, b = n.split("_", 1)
        return f"{_nev_tex(a)}_{{{b.replace('_', '')}}}"
    return n if len(n) == 1 else rf"\mathit{{{n}}}"


def _tex(n, p: int = 0) -> str:
    zar = lambda s, q: rf"\left({s}\right)" if q < p else s
    if isinstance(n, ast.Constant):
        return _szam_tex(float(n.value))
    if isinstance(n, ast.Name):
        return _nev_tex(n.id)
    if isinstance(n, ast.UnaryOp):
        return zar("-" + _tex(n.operand, 3), 3) if isinstance(n.op, ast.USub) else _tex(n.operand, p)
    if isinstance(n, ast.BinOp):
        op = type(n.op)
        if op is ast.Div:
            return rf"\frac{{{_tex(n.left)}}}{{{_tex(n.right)}}}"
        if op is ast.Pow:
            return zar(f"{{{_tex(n.left, 5)}}}^{{{_tex(n.right)}}}", 4)
        q = _PREC[op]
        jel = {ast.Add: " + ", ast.Sub: " - ", ast.Mult: r" \cdot "}[op]
        return zar(_tex(n.left, q) + jel + _tex(n.right, q + (op is not ast.Add and op is not ast.Mult)), q)
    if isinstance(n, ast.Call):
        a = [_tex(x) for x in n.args]
        f = n.func.id
        return {"sqrt": rf"\sqrt{{{a[0]}}}", "exp": rf"\exp\left({a[0]}\right)", "log": rf"\ln\left({a[0]}\right)",
                "ln": rf"\ln\left({a[0]}\right)", "log10": rf"\log_{{10}}\left({a[0]}\right)",
                "abs": rf"\left|{a[0]}\right|", "asin": rf"\arcsin\left({a[0]}\right)",
                "acos": rf"\arccos\left({a[0]}\right)", "atan": rf"\arctan\left({a[0]}\right)"}.get(f) \
            or rf"\{f}\left({', '.join(a)}\right)"
    return "?"


def latexre(kifejezes: str) -> str:
    """Program-alak → LaTeX (szedett előnézet; tizedesvessző)."""
    bal, fa = _fa(kifejezes)
    return (f"{_nev_tex(bal)} = " if bal else "") + _tex(fa)
