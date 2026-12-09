"""Biztonságos képlet-értelmező (D-terv D.4/B): felhasználói képletek (éltartam, főidő) kiértékelése `eval` NÉLKÜL.

A képletet a Python `ast` modulja elemzi, és CSAK a fehérlistán lévő elemek engedettek:
    számok; + − * / ** és előjel; zárójel; a megadott változónevek; a függvények:
    exp, log (természetes), log10, sqrt, min, max, abs; állandók: pi, e.
Minden más (attribútum, indexelés, más nevű hívás, import, lambda, összehasonlítás, karakterlánc, kulcsszavas
argumentum, …) ELUTASÍTVA, érthető magyar hibaüzenettel. A képlet „T = …” (vagy „t = …”) alakban is írható; az
egyenlőségjel bal oldala csak tájékoztató. A kiértékelés vektorizált (numpy), tizedesvessző is elfogadott.

    k = Keplet("T = 1.2e9 * vc**-4.5 * f**-2.7", valtozok=("vc", "f", "ap"))
    k(vc=np.array([200.0, 250.0]), f=0.3)
"""
from __future__ import annotations

import ast
import re
from typing import Iterable, Optional

import numpy as np

FUGGVENYEK = {"exp": np.exp, "log": np.log, "ln": np.log, "log10": np.log10, "sqrt": np.sqrt, "abs": np.abs,
              "min": np.minimum, "max": np.maximum,
              # szögfüggvények radiánban (R-terv: a Kienzle-, a marási forgácsvastagság- és a Woxén-képlethez)
              "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan}
ALLANDOK = {"pi": np.pi, "e": np.e}
_BINOP = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}


class KepletHiba(ValueError):
    """Hibás vagy nem engedélyezett képlet."""


def szintaktikai_uzenet(hiba: SyntaxError) -> str:
    """A Python angol szintaxishiba-üzenete → magyar, teendővel (a felhasználó javítani tudja)."""
    m = (hiba.msg or "").lower()
    if "never closed" in m or "was not closed" in m or "unexpected eof" in m:
        ok = "egy nyitó zárójel nincs lezárva – írd be a hiányzó „)” jelet"
    elif "unmatched" in m or "does not match" in m:
        ok = "fölösleges vagy rossz záró zárójel – ellenőrizd a zárójelpárokat"
    elif "perhaps you forgot a comma" in m or "invalid syntax" in m:
        ok = "hibás szerkezet – pl. két műveleti jel egymás után, hiányzó szorzásjel vagy hiányzó tag"
    elif "invalid decimal literal" in m or "invalid character" in m:
        ok = "érvénytelen karakter vagy szám – számban tizedesvessző vagy -pont legyen, a változónév ne kezdődjön számmal"
    else:
        ok = hiba.msg or "hibás szerkezet"
    # a lezáratlan zárójelnél a Python a kifejezés elejére mutat – ott a pozíció félrevezető volna
    hol = f" (kb. a(z) {hiba.offset}. karakternél)" if hiba.offset and "lezárva" not in ok else ""
    return f"A képlet nem értelmezhető: {ok}{hol}."


def _elokeszit(szoveg: str):
    s = szoveg.strip().replace("^", "**").replace("·", "*").replace("×", "*").replace("−", "-")
    # tizedesvessző számokban (1,5 → 1.5), de a függvény-argumentumok vesszője (max(a, b)) marad
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    bal = None
    if "=" in s:
        bal, s = s.split("=", 1)
        bal = bal.strip()
        if "=" in s:
            raise KepletHiba("A képletben legfeljebb egy egyenlőségjel lehet.")
    return bal, s.strip()


class Keplet:
    """Ellenőrzött, vektorizáltan kiértékelhető képlet."""

    def __init__(self, szoveg: str, valtozok: Iterable[str]):
        self.szoveg = szoveg
        self.valtozok = tuple(valtozok)
        self.bal, kifejezes = _elokeszit(szoveg)
        if not kifejezes:
            raise KepletHiba("Üres képlet.")
        try:
            fa = ast.parse(kifejezes, mode="eval")
        except SyntaxError as hiba:
            raise KepletHiba(szintaktikai_uzenet(hiba)) from None
        self._fa = fa.body
        self.hasznalt = set()
        self._ellenoriz(self._fa)

    # ------------------------------------------------------------------ ellenőrzés
    def _ellenoriz(self, n):
        if isinstance(n, ast.Constant):
            if not isinstance(n.value, (int, float)) or isinstance(n.value, bool):
                raise KepletHiba(f"Nem engedélyezett állandó: {n.value!r} (csak szám lehet).")
        elif isinstance(n, ast.Name):
            if n.id in self.valtozok:
                self.hasznalt.add(n.id)
            elif n.id not in ALLANDOK:
                raise KepletHiba(f"Ismeretlen név: „{n.id}”. Megengedett változók: {', '.join(self.valtozok)}; "
                                 f"állandók: pi, e; függvények: {', '.join(sorted(FUGGVENYEK))}.")
        elif isinstance(n, ast.BinOp):
            if type(n.op) not in _BINOP:
                raise KepletHiba("Nem engedélyezett művelet (csak + − * / ** használható).")
            self._ellenoriz(n.left); self._ellenoriz(n.right)
        elif isinstance(n, ast.UnaryOp):
            if not isinstance(n.op, (ast.USub, ast.UAdd)):
                raise KepletHiba("Nem engedélyezett egyoperandusú művelet.")
            self._ellenoriz(n.operand)
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in FUGGVENYEK:
                nev = n.func.id if isinstance(n.func, ast.Name) else "összetett kifejezés"
                raise KepletHiba(f"Nem engedélyezett függvény: „{nev}”. Megengedett: {', '.join(sorted(FUGGVENYEK))}.")
            if n.keywords:
                raise KepletHiba("Kulcsszavas argumentum nem használható.")
            vart = 2 if n.func.id in ("min", "max") else 1
            if len(n.args) != vart:
                raise KepletHiba(f"A(z) {n.func.id}() függvénynek {vart} argumentuma van.")
            for a in n.args:
                self._ellenoriz(a)
        else:
            raise KepletHiba(f"Nem engedélyezett elem a képletben: {type(n).__name__} "
                             "(csak számok, változók, + − * / **, zárójel és a megengedett függvények).")

    # ------------------------------------------------------------------ kiértékelés
    def _ertek(self, n, v):
        if isinstance(n, ast.Constant):
            return float(n.value)
        if isinstance(n, ast.Name):
            return v[n.id] if n.id in v else ALLANDOK[n.id]
        if isinstance(n, ast.BinOp):
            return _BINOP[type(n.op)](self._ertek(n.left, v), self._ertek(n.right, v))
        if isinstance(n, ast.UnaryOp):
            x = self._ertek(n.operand, v)
            return -x if isinstance(n.op, ast.USub) else x
        return FUGGVENYEK[n.func.id](*[self._ertek(a, v) for a in n.args])

    def __call__(self, **ertekek):
        hiany = self.hasznalt - set(ertekek)
        if hiany:
            raise KepletHiba(f"A képlet kiértékeléséhez hiányzik: {', '.join(sorted(hiany))}.")
        v = {k: np.asarray(ertekek[k], dtype=float) for k in self.hasznalt}
        with np.errstate(all="ignore"):
            return np.asarray(self._ertek(self._fa, v), dtype=float)

    def __repr__(self):
        return f"Keplet({self.szoveg!r})"

    # ------------------------------------------------------------------ szerkezet (egzakt megoldó feltétele)
    def kategoria(self, valtozok, feloldo=None) -> Optional[str]:
        """A kifejezés alakja a `valtozok` (döntési változók) szerint: „allando”, „monom” (c·Π xᵢ^aᵢ), „posinom”
        (monomok összege) vagy None (egyéb). A `feloldo(név)` egy közbülső (származtatott) név kategóriáját adja.
        Log-változókban a monom affin, a posinom logaritmusa konvex → geometriai programozás (egzakt megoldó)."""
        valtozok = set(valtozok)
        return _kategoria(self._fa, valtozok, feloldo or (lambda nev: None))


_RANG = {"allando": 0, "monom": 1, "posinom": 2}


def _kategoria(n, valtozok, feloldo) -> Optional[str]:
    if isinstance(n, ast.Constant):
        return "allando"
    if isinstance(n, ast.Name):
        if n.id in valtozok:
            return "monom"
        k = feloldo(n.id)                    # None: nem származtatott név (szám, állandó) · „egyeb”: nem posinom
        return "allando" if k is None else (None if k == "egyeb" else k)
    if isinstance(n, ast.UnaryOp):
        k = _kategoria(n.operand, valtozok, feloldo)
        return k if isinstance(n.op, ast.UAdd) or k == "allando" else None
    if isinstance(n, ast.Call):
        ks = [_kategoria(a, valtozok, feloldo) for a in n.args]
        return "allando" if all(k == "allando" for k in ks) else None
    if isinstance(n, ast.BinOp):
        a, b = _kategoria(n.left, valtozok, feloldo), _kategoria(n.right, valtozok, feloldo)
        if a is None or b is None:
            return None
        if a == b == "allando":
            return "allando"
        if isinstance(n.op, ast.Pow):
            if b != "allando":
                return None
            return a if a in ("allando", "monom") else None      # posinom hatványa általában nem posinom
        if isinstance(n.op, ast.Mult):
            return max(a, b, key=_RANG.get)
        if isinstance(n.op, ast.Div):                            # c / x^a is monom; posinom / monom posinom
            if b == "allando":
                return a
            return ("monom" if a in ("allando", "monom") else a) if b == "monom" else None
        if isinstance(n.op, ast.Add):
            return "posinom"
        return None                                              # kivonás változóval: nem posinom
    return None
