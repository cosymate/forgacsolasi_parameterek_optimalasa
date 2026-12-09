"""Grafikus felület (Streamlit) – E-terv: lépésenkénti varázsló.

    python -m streamlit run felulet/app.py

Szerkezet: app.py (belépési pont, oldalsáv, lépésváltás) · definiciok.py (lépések, műveletek, korlátok, feliratok) ·
allapot.py (a feladat állapota = a feladatleíró séma) · komponensek/ (kötelezőség, mezők, ponttábla, képletszerkesztő,
összefoglaló) · lepesek/ (kezdőlap és az 1–5. lépés) · sugo.py (súgó nézet). A számítási mag (forgacs_opt) változatlan.
"""
