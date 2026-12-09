# Forgácsolási paraméterek optimálása a felhasználó saját éltartam-összefüggésével

A BME GPK szakdolgozat („Forgácsolási paraméterek optimális értékének meghatározása mesterséges intelligencia
segítségével”, Rostás Máté) elektronikus melléklete.

A program a felhasználó éltartam-összefüggése (tetszőleges képlet) vagy mért éltartampontjai alapján
meghatározza a forgácsolási adatok optimumát. A főidő és a korlátok is képletként adhatók meg. Két
célfüggvényt kezel: a műveletelemre eső legkisebb költséget és a legkisebb időt. Mérési pontokból több
jelölt modellt illeszt (log-lineáris, szakaszos Taylor, Colding, Gauss-folyamat, RBF), közülük
keresztvalidációval választ. Az optimumot genetikus algoritmus, részecskeraj és cellás rács keresi,
log-konvex feladatnál pontos megoldó is fut.

## Követelmények

- **Python 3.12** (ezzel tesztelve). Letöltés: https://www.python.org/downloads/ – Windows alatt a telepítőben
  pipálja be az „Add python.exe to PATH” lehetőséget.
- Internet az első telepítéskor (a csomagok letöltéséhez; a telepített `.venv` mappa kb. 550 MB, a telepítés
  kb. 2 perc).
- A csomagok pontos verziói a `requirements.txt` fájlban vannak.

## Indítás – a legegyszerűbb út

**Windows:** dupla kattintás az `indit.bat` fájlra.
**macOS / Linux:** terminálban, ebben a mappában: `sh indit.sh`

Az első indítás létrehoz egy `.venv` virtuális környezetet, és telepíti a csomagokat (néhány perc). A program
ezután a böngészőben nyílik meg a http://localhost:8501 címen. A következő indítások már gyorsak.

## Indítás kézzel

A parancsokat **ebben a mappában** kell kiadni (a program innen olvassa a példákat és az adatokat).

Windows (PowerShell):

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m streamlit run felulet\app.py

macOS / Linux:

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m streamlit run felulet/app.py

## Használat

**Grafikus felület:** öt lépés (feladat leírása → korlátok → éltartam → költségek → eredmény). A kötelező
mezőket piros csillag jelöli. Az oldalsávban beépített példák tölthetők be. A dolgozatban bemutatott eset a
„Johansson et al. (2018): a C45E-eset a 22 mért pontból” példa. A feladat és az eredmény JSON-fájlba
menthető, és visszatölthető.

**Parancssor** (ugyanaz a számítás, feladatleíró JSON-fájllal; a `.venv` aktiválása után vagy a
`.venv\Scripts\python` paranccsal):

    python -m forgacs_opt peldak/m03_pontok.json
    python -m forgacs_opt peldak/c45_katalogus.json --json ki.json --abra abrak

**Tesztek:**

    python -m pytest tesztek

A teljes tesztcsomag (281 teszt) kb. 5 percig fut.

## Beépített példák (`peldak/`)

| Fájl | Tartalom |
|---|---|
| `m03_pontok.json` | Johansson et al. (2018): C45E hosszesztergálás, 22 mért éltartampont (a dolgozat B adatsora) |
| `m03_keplet.json` | Ugyanez az eset kiterjesztett Taylor-képletként |
| `c45_katalogus.json` | Gyártói katalógusadatból (Seco, Sandvik) képzett pontok |
| `uzemi_minta.json` | Katalógus- és üzemi (darab/él) pontok – kitalált számokkal, szemléltetés |
| `homlokmaras_minta.json`, `furas_minta.json` | Marás és fúrás – kitalált állandókkal, szemléltetés |

## A mappa tartalma

- `felulet/` – a grafikus felület (belépési pont: `felulet/app.py`)
- `forgacs_opt/` – a számítási mag:
  - `feladatleiro.py` – a feladat beolvasása
  - `kepletertelmezo.py` – biztonságos képletértelmező
  - `modellalkotas/` – modellalkotás pontokból, modellválasztás, szimbolikus regresszió
  - `optimum.py`, `genetikus.py`, `raj.py`, `egzakt.py`, `portfolio.py` – optimálás
  - `kimenet.py`, `abrak_d.py` – eredmény és ábrák
  - `cli.py` – parancssor
- `peldak/` – a beépített példafeladatok
- `adat/` – gyártói adatok (Seco, Sandvik katalógusokból) és a régi adatbázis
- `tesztek/` – automatikus tesztek (pytest)
- `requirements.txt`, `indit.bat`, `indit.sh` – telepítés és indítás

Mértékegységek: v_c m/min · f mm/ford · f_z mm/fog · a_p, a_e, D, L mm · T, t min · P kW · M Nm · Ra µm ·
költség Ft.

---

*English summary.* Cutting-parameter optimisation from the user's own tool-life formula or measured
tool-life points (BSc thesis, Budapest University of Technology and Economics). Requires Python 3.12. Run
`indit.bat` (Windows) or `sh indit.sh` (macOS/Linux), or manually create a virtual environment, run
`pip install -r requirements.txt`, then run `python -m streamlit run felulet/app.py` from this folder.
Tests: `python -m pytest tesztek`.
