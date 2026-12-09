"""Parancssori belépési pont.

    python -m forgacs_opt feladat.json [--json ki.json] [--abra mappa]   # a D-terv fő útvonala (feladatleíró fájl)
    python -m forgacs_opt --regi M03 --D 80 --L 200 --ap 2.5 --Ra 6.3   # a régi (adatbázis-alapú) parancssor

A régi parancssor a `--regi` kapcsoló nélkül is elindul, ha az első argumentum adatbázis-modellazonosító (pl. M03)
vagy a régi kapcsolók egyike (--lista).
"""
from __future__ import annotations

import re
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--regi" in argv:
        argv.remove("--regi")
        from .regi_cli import main as regi
        return regi(argv)
    if argv and (re.fullmatch(r"M\d+", argv[0]) or argv[0] == "--lista"):
        from .regi_cli import main as regi
        return regi(argv)
    from .cli import main as uj
    return uj(argv)


if __name__ == "__main__":
    sys.exit(main())
