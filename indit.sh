#!/usr/bin/env sh
# Forgácsolási paraméterek optimálása – indítás macOS / Linux alatt: sh indit.sh
# Első indításkor létrehoz egy .venv virtuális környezetet és telepíti a csomagokat (internet kell, pár perc).
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv || { echo "Nem található Python 3. Telepítse a Python 3.12-t."; exit 1; }
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt || exit 1
fi
echo "A program a böngészőben nyílik meg (http://localhost:8501). Leállítás: Ctrl+C."
.venv/bin/python -m streamlit run felulet/app.py
