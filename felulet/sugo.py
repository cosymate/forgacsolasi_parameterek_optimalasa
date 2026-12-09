"""Súgó nézet (E.6): hogyan működik a program – folyamatábra, a három éltartam-megadási mód, modellválasztás, mért
tartomány és extrapoláció, a gyártói adatok korlátai, szójegyzék."""
import streamlit as st

from .komponensek.mezok import ugrik

FOLYAMAT = """digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#2a78d6", fontname="Helvetica", fontsize=11];
  edge [color="#6b7280"];
  m [label="1. Feladat\\n(változók, főidő-képlet)"]; g [label="2. Korlátok\\n(képletek)"];
  e [label="3. Éltartam\\npontok / képlet"]; mo [label="modellalkotás\\n(Taylor, szakaszos, GP, …)"];
  k [label="4. Költségek"]; o [label="optimálás\\n(egzakt, GA, PSO, cellás rács)"]; r [label="5. Legolcsóbb és\\nleggyorsabb beállítás"];
  m -> g -> o; e -> mo -> o; k -> o; o -> r;
}"""


def megjelenit():
    st.subheader("Hogyan működik a program?")
    st.button("← Vissza a feladathoz", on_click=ugrik, args=(st.session_state.get("elozo_lepes", "muvelet"),))
    st.graphviz_chart(FOLYAMAT)
    st.markdown("""
**Mire épül?** Csak a te képleteidre és adataidra: a döntési változókra (pl. vágósebesség, előtolás), a főidő- és a
korlátképletekre és az éltartamra (saját pontok vagy saját képlet). A program bármely műveletet kezel, amelynek a főideje
felírható. Alapelv: t_g = forgácsolási úthossz / előtolási sebesség, v_f = n·f, n = 1000·vc/(π·D). Kitöltött feladatot
a példák mutatnak (oldalsáv).

**Mit számol?** A beállítást úgy, hogy a műveletelemre eső **költség** vagy **idő** a legkisebb legyen. Mindkettő a főidőből és az éltartamból adódik: rövidebb éltartam gyakoribb szerszámcserét,
lassabb forgácsolás hosszabb főidőt jelent – az optimum a kettő egyensúlya, a korlátokon belül.

**Korlátok:** minden korlát egy képlet alsó és/vagy felső határral (pl. fordulatszám = 1000·vc/(π·D) ≤ n_max). A 2. lépés
minden korlátnál kiírja, mennyi a képlet értéke a változók tartományának közepén, és teljesül-e ott.

**Két út az éltartam megadására**
- *Saját mérési pontjaim vannak* – mérés, katalógusérték, üzemi tapasztalat (élenként legyártott darab × egy műveletelem
  főideje = éltartam percben). A program ezekből maga épít modellt. Már 2–3 különböző beállítás is használható; minél
  több és változatosabb, annál megbízhatóbb. A ponttábla CSV-be menthető és onnan tölthető.
- *Saját képletem van* – bármilyen alakú képlet ismert állandókkal (pl. Taylor-összefüggés a szakirodalomból); Wordből is
  bemásolható (Egyenlet → LaTeX formátum). Ha tisztán hatványszorzat, a program egzakt megoldóval is ellenőriz.

**Jelölés:** a mértékegység mindenhol szögletes zárójelben áll, pl. vc [m/min]; a kötelező adatot piros csillag jelöli.

**Modellválasztás egyszerűen:** a program több modellt illeszt (Taylor-típusú; szakaszos Taylor, ha a sebességtartomány
egyes részein más a meredekség; Colding, ha a he képlete meg van adva; rugalmas Gauss-folyamat …), és egy-egy pontot
kihagyva megnézi, melyik jósolja meg jobban a kihagyott pontot. Kevés pontnál az egyszerűbb modell nyer – a rugalmas modellek
csak elegendő pontnál választhatók. A program azt is jelzi, ha az adatok log-log ábrán nem egyenes mentén vannak.

**Szimbolikus regresszió (sok pontnál):** legalább 20, inkább 30 vagy több pontnál a 3. lépésben azt is kérheted, hogy
a program a képlet *alakját* is maga keresse meg (genetikus programozás). A jelölt képleteket olyan pontokon méri, amelyek
az illesztésben nem vettek részt (5-szörös keresztvalidáció), és közel azonos hibánál az egyszerűbbet választja. Ha a
képlet ezeken a pontokon nem érdemben pontosabb a Taylor-típusú modellnél, a Taylor-típusúval számol (éltartamra gyakran
ez a helyzet). A keresést több véletlenszám-maggal megismétli, és jelzi, ha a képlet alakja futásról futásra változik
(„a képletalak bizonytalan”). A kapott képlet átvehető a „Saját képletem van” útra, és ott szerkeszthető.

**Bizonytalanság – két burkoló görbe:** pontokból épített modellnél a program a 95%-os sáv alsó (óvatos) és felső
burkolójával is kiszámolja az optimumot; a különbség a döntés kockázata (Részletek → Döntési sáv). Az *óvatos optimum*
(haladó beállítás) olyan éltartammal számol, amelyet a szerszám a választott valószínűséggel (pl. 84 %, 90 %, 95 %)
legalább elér.

**Mért tartomány és extrapoláció:** a modell csak ott megbízható, ahol pontok vannak. A program alapból nem javasol beállítást
a pontok tartományán kívül; ha mégis (haladó beállítás), jelzi. Ha egy változó csak szűk tartományban változik a
pontokban, a hatása nem becsülhető megbízhatóan: a program ezt jelzi, és tartománybővítő próbát javasol.

**A gyártói adatok korlátai:** a katalógus-vágósebességek rögzített (többnyire 15 perces) éltartamra szólnak; a Sandvik
éltartam-korrekciója egyetlen táblázat minden anyagra és lapkára. Ezért a saját (üzemi) adat a legértékesebb.

**Szójegyzék:** vc – vágósebesség [m/min] · f – előtolás [mm/ford] · fz – fogankénti előtolás [mm/fog] · ap – fogásmélység [mm] ·
ae – fogásszélesség [mm] · T – éltartam, forgácsolási idő az élcseréig [min] · t_g – főidő [min] · K_M – gépóradíj [Ft/min] ·
K_sz – élköltség (egy élre jutó szerszámköltség) [Ft/él] · t_cs – szerszámcsere-idő [min] · K_e, t_e – a műveletelemre eső
költség [Ft] és idő [min] · t_mell – a műveletelemre eső mellékidő [min] (csak a kiírt értékhez; ha a darabon csak ez az egy műveletelem készül, K_e + K_M·t_mell és t_e + t_mell egyben a darabköltség és a darabidő) ·
kc1.1 [N/mm²], mc – a vágóerő (Kienzle) állandói.
""")
