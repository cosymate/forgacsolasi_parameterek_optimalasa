"""Forgácsolási paraméterek optimalizálása – esztergálás (szakdolgozat)."""
from .modellek import (Tartomany, TaylorModell, KienzleModell, HatvanyEroModell,
                       GeometriaiRa, IllesztettRa)
from .folyamat import Gep, Gazdasagi, Feladat, Szerszam, ForgacstoresiAblak, ertekel
from .genetikus import GABeallitas, optimalizal_ga
from .optimalizalas import optimalizal
from .tobbfogas import TobbfogasosFeladat, Fogasterv, fogasterv, optimalizal_tobbfogas
from .adatbazis import Adatbazis
from . import referencia
