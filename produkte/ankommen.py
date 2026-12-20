"""Wandsystem „Ankommen“ – Leiste und Module (Maße in mm).
Koordinaten im Gebrauch: x = entlang der Wand, y = von der Wand weg, z = nach oben."""
from manifold3d import Manifold, CrossSection

# ---------- Parameter / Maßkette ----------
L_LEISTE = 240          # passt auf 256er-Bett mit 8 mm Rand je Seite
RUECKEN_Y = 4           # Rückwand der Leiste
NUT_Y = (4, 12)         # Nut (offen nach oben), 8 mm breit
LIPPE_Y = (12, 18)      # vordere Lippe, 6 mm (Biegung in Schichtrichtung)
BODEN_Z = (14, 18)      # Nutboden
LIPPE_OBEN = 42
RUECKEN_OBEN = 48
RUECKEN_UNTEN = -20     # Rücken nach unten verlängert: Platz für Schrauben unter der 45°-Fase
SCHRAUBE_Z = -10; SCHRAUBE_D = 4.5; SENK_D = 9.0
# Modul-Aufhängung
ZUNGE_Y = (5.5, 10.5)   # 5 mm Zunge in 8 mm Nut -> je 1,5 mm Luft
ZUNGE_UNTEN = 19        # 1 mm über Nutboden (setzt sich beim Belasten auf)
BRUECKE_Z = (46, 52)    # 4 mm über Lippe
PLATTE_Y = (19, 23)     # 1 mm vor der Lippe

def prisma(punkte_yz, breite):
    """2D-Profil (y,z) über die Breite in x extrudieren."""
    cs = CrossSection([punkte_yz])
    m = Manifold.extrude(cs, breite)            # (u,v,w) = (y,z,x)
    return m.transform([[0,0,1,0],[1,0,0,0],[0,1,0,0]])  # -> (x,y,z)

def rechteck(y0, y1, z0, z1):
    return [(y0,z0),(y1,z0),(y1,z1),(y0,z1)]

def box(y0,y1,z0,z1,breite):
    return prisma(rechteck(y0,y1,z0,z1), breite)

def leiste(L=L_LEISTE):
    fase = [(RUECKEN_Y, BODEN_Z[0]-(LIPPE_Y[1]-RUECKEN_Y)), (LIPPE_Y[1], BODEN_Z[0]), (RUECKEN_Y, BODEN_Z[0])]
    m = box(0, RUECKEN_Y, RUECKEN_UNTEN, RUECKEN_OBEN, L) \
      + prisma(fase, L) \
      + box(RUECKEN_Y, LIPPE_Y[1], *BODEN_Z, L) \
      + box(*LIPPE_Y, BODEN_Z[0], LIPPE_OBEN, L)
    for x in (30, L-30):
        loch = Manifold.cylinder(20, SCHRAUBE_D/2, SCHRAUBE_D/2, 48).translate((0,0,-10))
        senk = Manifold.cylinder(SENK_D/2, 0, SENK_D/2, 48)  # 90°-Senkung, Spitze innen
        senk = senk.translate((0,0,RUECKEN_Y-SENK_D/2))
        werkz = (loch + senk).transform([[1,0,0,0],[0,0,1,0],[0,-1,0,0]])  # z-Achse -> y-Achse
        m = m - werkz.translate((x, 0, SCHRAUBE_Z))
    return m

def aufhaengung(z_platte_unten, breite):
    return box(*ZUNGE_Y, ZUNGE_UNTEN, BRUECKE_Z[1], breite) \
         + box(ZUNGE_Y[0], PLATTE_Y[1], *BRUECKE_Z, breite) \
         + box(*PLATTE_Y, z_platte_unten, BRUECKE_Z[1], breite)

def haken(breite=20):
    arm = [(23,18),(46,18),(46,38),(38,38),(38,26),(23,26)]
    return aufhaengung(18, breite) + prisma(arm, breite)

def schluesselleiste(breite=120):
    profil = [(23,8),(38,8),(38,20),(34,20),(34,13),(23,13)]
    keil = [(23,13),(29,13),(23,19)]            # Verstärkung 45°
    return aufhaengung(8, breite) + prisma(profil, breite) + prisma(keil, breite)

def ablage(breite=160):
    profil = [(23,10),(102,10),(102,26),(98,26),(98,14),(23,14)]
    keil = [(23,14),(38,14),(23,29)]            # 45°-Knotenblech
    return aufhaengung(10, breite) + prisma(profil, breite) + prisma(keil, breite)
