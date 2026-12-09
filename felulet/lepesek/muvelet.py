"""1. lépés – A feladat leírása (R-terv R1, konzultáció 2026-10-27; felületi átdolgozás 2026-10-28): a program CSAK a
felhasználó saját képleteire épül – döntési változók · segédmennyiségek · főidő-képlet. Sablonválasztó nincs a
felületen (a forgacs_opt.sablonok a régi feladatleírók átalakítására és a tesztekre marad); a régi, műveletkártyás
felület: regi/felulet_e/."""
import streamlit as st

from ..komponensek.feladat_urlap import feladat_urlap
from ..komponensek.mezok import fejlec, hianylista, lab


def megjelenit(fd):
    hely = fejlec("muvelet")
    st.caption("Írd le a műveletet a saját képleteiddel: mit keressen a program (döntési változók), milyen állandó adatok "
               "kellenek, és hogyan számolható a főidő. Kitöltött mintát az oldalsáv példái mutatnak.")
    feladat_urlap(fd)
    # [2026-11-10] a „Munkadarab anyaga” innen kikerült: ott kérjük, ahol hat az eredményre – a vágóerő-adat választója
    # mellett (2. lépés) és a gyártói katalógus-segédben (3. lépés) –, így az üres lépés elfér egy képernyőn (E.9)
    lab(fd, "muvelet", hianylista(hely, fd, "muvelet"))
