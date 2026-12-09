"""Az éltartam-összefüggés megadása (D-terv D.4): család + paraméterek, szabad képlet, pontok (ponttábla)."""
from .modell import (ColdingEltartam, EltartamModell, KepletModell, LoglinModell, egyszeru_taylor,
                     ellenoriz_mintakon, fo_valtozo, kiterjesztett_taylor)
from .pontok import (ALAPSULY, FORRASOK, KATALOGUS, SZARMAZTATOTT, alap_suly, forras_cimke, forras_felirat, katalogusbol,
                     szarmaztatott, azonosithatosag, darab_bol, ellenoriz, hasznalt, hozzaad, katalogus_bol,
                     kitolt, korrekcios_szorzo, pont, uj_ponttabla)
