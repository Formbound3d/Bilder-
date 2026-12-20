"""Formbound Knoten – Knotenplatten für Latten-Rahmen unter der Dachschräge (Maße in mm).
Platte liegt flach (Druckbett), Ränder stehen hoch, Latte wird von der offenen Seite eingelegt und verschraubt."""
import math
from manifold3d import Manifold, CrossSection

LATTE_B = 40      # Lattenbreite in der Rahmenebene
LATTE_T = 20      # Lattendicke
LUFT = 1.0        # je Seite: Holz schwankt, großzügig
TASCHE = LATTE_B + 2*LUFT   # 42
WAND = 4; RAND_H = 14; PLATTE = 5; ARM = 70
SCHRAUBE_D = 4.5; SENK_D = 9.0

def r0(phi):
    """Abstand der Taschen vom Knotenmittelpunkt, damit sich Taschen nicht überschneiden."""
    return (TASCHE/2 + WAND) / math.tan(math.radians(phi)/2) + 1.0

def _rect(s0, s1, t0, t1):
    return CrossSection([[(s0,t0),(s1,t0),(s1,t1),(s0,t1)]])

def knoten(phi):
    a0 = r0(phi); richtungen = [-90.0, -90.0 + phi]
    aussen, innen = [], []
    for th in richtungen:
        o = _rect(a0-WAND, a0+ARM, -(TASCHE/2+WAND), TASCHE/2+WAND).rotate(th)
        i = _rect(a0, a0+ARM+1, -TASCHE/2, TASCHE/2).rotate(th)
        aussen.append(o); innen.append(i)
    platte_cs = CrossSection.batch_hull(aussen + [CrossSection.circle(TASCHE/2+WAND, 64)])
    platte = Manifold.extrude(platte_cs, PLATTE)
    rand_cs = CrossSection.batch_boolean(aussen, __import__('manifold3d').OpType.Add) \
              - CrossSection.batch_boolean(innen, __import__('manifold3d').OpType.Add)
    rand = Manifold.extrude(rand_cs, RAND_H).translate((0,0,PLATTE))
    m = platte + rand
    for th in richtungen:
        c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
        for d in (a0+18, a0+52):
            loch = Manifold.cylinder(PLATTE+2, SCHRAUBE_D/2, SCHRAUBE_D/2, 40).translate((0,0,-1))
            senk = Manifold.cylinder(SENK_D/2, SENK_D/2, 0, 40)   # unten breit (Kopf auf Außenseite)
            m = m - (loch + senk).translate((d*c, d*s, 0))
    return m, a0, richtungen

def latte_in_tasche(a0, th, laenge=300):
    """Latte, wie eingelegt: mittig in der Tasche, auf der Platte liegend."""
    cs = _rect(a0+0.5, a0+0.5+laenge, -LATTE_B/2, LATTE_B/2).rotate(th)
    return Manifold.extrude(cs, LATTE_T).translate((0,0,PLATTE))

# ---- Rahmen für ein Kniestock-Regal ----
def rahmen(kniestock=800, tiefe=400, neigung=40):
    """Knotenpunkte und Winkel eines Seitenrahmens (Rahmenebene x=Raum, z=oben)."""
    vorn_h = kniestock + tiefe*math.tan(math.radians(neigung))
    knoten_ = {"hinten_oben": 90+neigung, "vorn_oben": 90-neigung, "hinten_unten": 90, "vorn_unten": 90}
    mitten = {"hinten_oben": (0,kniestock), "vorn_oben": (tiefe,vorn_h), "hinten_unten": (0,0), "vorn_unten": (tiefe,0)}
    # Latten: Mittenabstand minus r0 an beiden Enden minus 0,5 mm Luft je Ende
    latten = {
        "hinten (Kniestock)": (kniestock, "hinten_unten", "hinten_oben"),
        "vorn": (vorn_h, "vorn_unten", "vorn_oben"),
        "oben schräg": (tiefe/math.cos(math.radians(neigung)), "hinten_oben", "vorn_oben"),
        "unten": (tiefe, "hinten_unten", "vorn_unten")}
    zuschnitt = {k: round(l - r0(knoten_[a]) - r0(knoten_[b]) - 1.0) for k,(l,a,b) in latten.items()}
    return knoten_, mitten, zuschnitt, vorn_h
