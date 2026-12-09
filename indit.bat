@echo off
rem Forgacsolasi parameterek optimalasa - inditas Windows alatt (dupla kattintas).
rem Elso inditaskor letrehoz egy .venv virtualis kornyezetet es telepiti a csomagokat (internet kell, par perc).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtualis kornyezet letrehozasa...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo Nem talalhato Python. Telepitse a Python 3.12-t: https://www.python.org/downloads/
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo A csomagok telepitese nem sikerult.
        pause
        exit /b 1
    )
)
echo A program a bongeszoben nyilik meg (http://localhost:8501). Leallitas: Ctrl+C ebben az ablakban.
".venv\Scripts\python.exe" -m streamlit run felulet\app.py
pause
