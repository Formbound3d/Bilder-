"""Wandsystem „Ankommen“ v2 – ausgearbeitet (Maße in mm).
Koordinaten im Gebrauch: x = entlang der Wand, y = von der Wand weg, z = nach oben.
Neu gegenüber v1:
 - Raster 10 mm: senkrechte Rastrippen auf der Lippe, passende V-Nuten in der Modulplatte
   -> Module verrutschen nicht seitlich, zum Umsetzen anheben.
 - Zunge 6 mm (1 mm Luft je Seite), Platte 5 mm.
 - Alle Profile mit Radien, Stirnkanten unten 40°-Fase / oben gerundet (Minkowski).
"""
import numpy as np
from manifold3d import Manifold, CrossSection
from shapely.geometry import Polygon, Point, MultiPolygon
from shapely.ops import unary_union

RASTER = 10.0
L_LEISTE = 240
RUECKEN_Y = 4; NUT_Y = (4, 12); LIPPE_Y = (12, 18); BODEN_Z = (14, 18)
LIPPE_OBEN = 42; RUECKEN_OBEN = 48; RUECKEN_UNTEN = -20
SCHRAUBE_Z = -10; SCHRAUBE_D = 4.5; SENK_D = 9.0
ZUNGE_Y = (5, 11); ZUNGE_UNTEN = 19
BRUECKE_Z = (46, 52)
PLATTE_Y = (19, 24)
# Rastrippe (auf Lippe, y = 18 ... 20,8), 45°-Flanken
RIPPE_H = 2.8; RIPPE_SPITZE = 0.3
NUT_LUFT = 0.4

# ---------------- 2D-Werkzeuge (shapely, Koordinaten y,z) ----------------
def strich(punkte, radien, n=48):
    """Verjüngter Strich: Hülle aufeinanderfolgender Kreise."""
    teile = []
    for (p, r), (q, s) in zip(zip(punkte, radien), zip(punkte[1:], radien[1:])):
        teile.append(unary_union([Point(p).buffer(r, n), Point(q).buffer(s, n)]).convex_hull)
    return unary_union(teile)

def rechteck(y0, y1, z0, z1):
    return Polygon([(y0, z0), (y1, z0), (y1, z1), (y0, z1)])

def kehle(p, r):      # konkave Ecken ausrunden
    return p.buffer(r, 48).buffer(-r, 48)

def runde(p, r):      # konvexe Ecken abrunden
    return p.buffer(-r, 48).buffer(r, 48)

def zu_cs(p):
    if isinstance(p, MultiPolygon):
        p = max(p.geoms, key=lambda g: g.area)
    p = p.simplify(0.02)
    ring = list(p.exterior.coords)[:-1]
    if Polygon(ring).exterior.is_ccw is False:
        ring = ring[::-1]
    return CrossSection([ring])

# ---------------- 3D-Werkzeuge ----------------
U = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]]     # (y,z,x) -> (x,y,z)

def prisma(p, breite, x0=0.0):
    return Manifold.extrude(zu_cs(p), breite).transform(U).translate((x0, 0, 0))

def kern(r, seg=20):
    """Werkzeug für die Stirnkanten, Achse entlang x: Kegel 40° nach -x (Druckbett), Halbkugel nach +x."""
    pts = []
    for i in range(seg):
        a = 2*np.pi*i/seg
        pts.append((0, r*np.cos(a), r*np.sin(a)))
    pts.append((-1.2*r, 0, 0))
    for j in range(1, 5):
        b = np.pi/2*j/5
        for i in range(seg):
            a = 2*np.pi*i/seg
            pts.append((r*np.sin(b), r*np.cos(b)*np.cos(a), r*np.cos(b)*np.sin(a)))
    pts.append((r, 0, 0))
    return Manifold.hull_points(pts)

def modul_koerper(p, breite, r):
    """Profil p (y,z) über breite extrudieren, alle Kanten gebrochen: Profil um r schrumpfen,
    kürzer extrudieren, mit Kern wieder aufblasen -> Maße außen bleiben exakt."""
    innen = p.buffer(-r, 48)
    m = Manifold.extrude(zu_cs(innen), breite - 2.2*r).transform(U).translate((1.2*r, 0, 0))
    return m.minkowski_sum(kern(r))

def rippe_xy(x, aufmass=0.0):
    """Querschnitt (x,y) einer Rastrippe bzw. -nut (aufmass = Luft)."""
    hb = RIPPE_H + RIPPE_SPITZE   # halbe Basisbreite bei y = 18 (45°)
    pts = [(x - hb, LIPPE_Y[1] - 0.5), (x + hb, LIPPE_Y[1] - 0.5),
           (x + RIPPE_SPITZE, LIPPE_Y[1] + RIPPE_H), (x - RIPPE_SPITZE, LIPPE_Y[1] + RIPPE_H)]
    # 0,5 mm in die Lippe hinein, damit verschmolzen
    poly = Polygon([(pts[0][0] + 0.5, pts[0][1]), (pts[1][0] - 0.5, pts[1][1]), pts[2], pts[3]])
    poly = Polygon([(x - hb - 0.5, LIPPE_Y[1] - 0.5), (x + hb + 0.5, LIPPE_Y[1] - 0.5),
                    (x + RIPPE_SPITZE, LIPPE_Y[1] + RIPPE_H), (x - RIPPE_SPITZE, LIPPE_Y[1] + RIPPE_H)])
    if aufmass:
        poly = poly.buffer(aufmass, join_style=2)
    return poly

def prisma_z(poly_xy, z0, z1):
    ring = list(poly_xy.exterior.coords)[:-1]
    if not Polygon(ring).exterior.is_ccw:
        ring = ring[::-1]
    return Manifold.extrude(CrossSection([ring]), z1 - z0).translate((0, 0, z0))

# ---------------- Leiste ----------------
def leiste_profil():
    ruecken = rechteck(0, RUECKEN_Y, RUECKEN_UNTEN, RUECKEN_OBEN)
    fase = Polygon([(RUECKEN_Y - 0.5, BODEN_Z[0] - (LIPPE_Y[1] - RUECKEN_Y + 0.5)), (LIPPE_Y[1], BODEN_Z[0]),
                    (RUECKEN_Y - 0.5, BODEN_Z[0])])
    boden = rechteck(RUECKEN_Y - 0.5, LIPPE_Y[1], *BODEN_Z)
    lippe = rechteck(*LIPPE_Y, BODEN_Z[0], LIPPE_OBEN)
    p = unary_union([ruecken, fase, boden, lippe])
    p = kehle(p, 1.0)                      # Kehlen in der Nut (Schmutz, Kerbwirkung)
    p = runde(p, 1.5)                      # Kanten oben an Lippe und Rücken
    # Standfläche (Druckbett) eckig lassen, sonst Überhang an der ersten Schicht
    return unary_union([p, rechteck(0, RUECKEN_Y, RUECKEN_UNTEN, RUECKEN_UNTEN + 8)])

def leiste(L=L_LEISTE):
    m = prisma(leiste_profil(), L)
    # Rastrippen alle 10 mm, Flankenprofil (y,z): unten 51° Anlauf, oben 45° Einführschräge
    seite = Polygon([(LIPPE_Y[1] - 1, BODEN_Z[0] - 1), (LIPPE_Y[1], BODEN_Z[0]),
                     (LIPPE_Y[1] + RIPPE_H, BODEN_Z[0] + 3.5), (LIPPE_Y[1] + RIPPE_H, LIPPE_OBEN - 3.2),
                     (LIPPE_Y[1], LIPPE_OBEN - 0.4), (LIPPE_Y[1] - 1, LIPPE_OBEN - 0.4)])
    huelle = prisma(seite, L)
    rippen = [prisma_z(rippe_xy(RASTER/2 + RASTER*k), BODEN_Z[0] - 2, LIPPE_OBEN + 1)
              for k in range(int(L // RASTER))]
    m = m + (Manifold.batch_boolean(rippen, OpType_add()) ^ huelle)
    for x in (30, L - 30):
        loch = Manifold.cylinder(20, SCHRAUBE_D/2, SCHRAUBE_D/2, 48).translate((0, 0, -10))
        senk = Manifold.cylinder(SENK_D/2, 0, SENK_D/2, 48).translate((0, 0, RUECKEN_Y - SENK_D/2))
        werkz = (loch + senk).transform([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0]])
        m = m - werkz.translate((x, 0, SCHRAUBE_Z))
    return m

def OpType_add():
    from manifold3d import OpType
    return OpType.Add

# ---------------- Aufhängung (für alle Module gleich) ----------------
def aufhaengung_profil(z_platte_unten):
    zunge = rechteck(*ZUNGE_Y, ZUNGE_UNTEN, BRUECKE_Z[1])
    zunge = runde(zunge, 1.5)                                  # Einführradius unten
    bruecke = rechteck(ZUNGE_Y[0], PLATTE_Y[1], *BRUECKE_Z)
    platte = rechteck(*PLATTE_Y, z_platte_unten, BRUECKE_Z[1])
    p = kehle(unary_union([zunge, bruecke, platte]), 1.0)
    return p

def modul(profil_vorn, breite, z_platte_unten, r_kante=1.0, kehle_r=6.0, extra=None, runde_r=0.8):
    """profil_vorn: sichtbarer Teil vor der Platte (y >= 24), wird mit der Plattenfront verrundet."""
    front = rechteck(PLATTE_Y[1] - 3, PLATTE_Y[1], z_platte_unten, BRUECKE_Z[1])
    vorn = kehle(unary_union([front, profil_vorn]), kehle_r)
    vorn = vorn.intersection(rechteck(PLATTE_Y[1] - 3, 500, -500, 500))   # nichts hinter die Platte
    p = unary_union([aufhaengung_profil(z_platte_unten), vorn] + ([extra] if extra is not None else []))
    p = runde(p, runde_r)
    m = modul_koerper(p, breite, r_kante)
    nuten = [prisma_z(rippe_xy(RASTER/2 - 0.5 + RASTER*k, NUT_LUFT), z_platte_unten - 5, LIPPE_OBEN + 1.5)
             for k in range(int(round((breite + 1)/RASTER)))]
    nut_huelle = prisma(rechteck(PLATTE_Y[0] - 1, PLATTE_Y[0] + RIPPE_H - 1 + NUT_LUFT + 0.01, -200, 200), breite + 2, -1)
    return m - (Manifold.batch_boolean(nuten, OpType_add()) ^ nut_huelle), p

def breite_raster(n):
    return RASTER*n - 1.0

# ---------------- Module ----------------
Y0 = PLATTE_Y[1]   # 24 – Plattenfront

def kleiderhaken():
    arm = strich([(22, 30), (36, 27.5), (48, 27.5), (56, 31), (61, 38), (62, 45)],
                 [8, 7, 6.2, 5.4, 4.8, 4.6])
    knauf = Point(61.8, 46.5).buffer(5.6, 64)
    return modul(unary_union([arm, knauf]), breite_raster(2), 8, r_kante=1.4, kehle_r=8)

def doppelhaken():
    unten = strich([(22, 14), (38, 10.5), (54, 10.5), (66, 15), (73, 23), (75, 31)],
                   [8.5, 7.2, 6.4, 5.6, 5.0, 4.8])
    knauf_u = Point(75, 33).buffer(5.8, 64)
    oben = strich([(22, 41), (32, 40.5), (39, 44), (41.5, 49)], [5.5, 4.8, 4.2, 4.0])
    knauf_o = Point(41.5, 50.5).buffer(4.6, 64)
    return modul(unary_union([unten, knauf_u, oben, knauf_o]), breite_raster(2), 2, r_kante=1.4, kehle_r=7)

def schluessel_punkt():
    arm = strich([(22, 30), (34, 28.5), (41, 30), (43.5, 35)], [3.6, 3.0, 2.8, 2.8])
    kugel = Point(43.5, 38.5).buffer(4.0, 64)
    return modul(unary_union([arm, kugel]), breite_raster(1), 18, r_kante=1.0, kehle_r=4)

def schluessel_bogen():
    arm = strich([(22, 24), (34, 20), (46, 22), (52, 30), (52.5, 39)], [3.8, 3.2, 3.0, 3.0, 2.8])
    kugel = Point(52, 41.5).buffer(3.8, 64)
    return modul(unary_union([arm, kugel]), breite_raster(1), 14, r_kante=1.0, kehle_r=4)

# Federriegel (Clip): Riegel öffnet nur nach innen/unten, oben sperrt die Nase
CLIP = dict(riegel_d=1.4, spalt_min=0.8)
def schluessel_clip():
    arm = strich([(22, 26), (36, 24), (46, 27), (50, 35), (49.5, 42)], [4.0, 3.5, 3.2, 3.0, 3.0])
    nase = strich([(49.5, 44.6), (45.6, 45.2)], [2.4, 1.5])
    t = CLIP["riegel_d"]/2
    riegel = strich([(22.5, 47.5), (45.0, 41.6)], [t, t])
    haken = unary_union([arm, nase])
    # Riegel getrennt verrunden: eine gemeinsame Kehle würde die 0,8-mm-Spalte zuschmieren
    riegel_k = kehle(unary_union([rechteck(PLATTE_Y[1] - 3, PLATTE_Y[1], 30, 52), riegel]), 1.0)
    return modul(haken, breite_raster(2), 18, r_kante=0.5, kehle_r=3, runde_r=0.5, extra=riegel_k), haken, riegel
    return modul(vorn, breite_raster(2), 18, r_kante=0.5, kehle_r=3, runde_r=0.5), haken, riegel

def ablage():
    boden = rechteck(20, 100, 10, 14)
    lippe = strich([(98, 11), (98, 23)], [2.0, 2.0])
    stuetze = Polygon([(20, 10), (44, 10), (20, -10)])
    vorn = kehle(unary_union([boden, lippe]), 3.0)
    return modul(unary_union([vorn, stuetze]), breite_raster(16), -10, r_kante=1.2, kehle_r=4)

def postfach():
    boden = rechteck(20, 54, -60, -56)
    wand = strich([(52, -58), (52, -14)], [2.0, 2.0])
    vorn = kehle(unary_union([boden, wand]), 4.0)
    fuss = rechteck(0.3, PLATTE_Y[0] + 0.5, -60, -53)       # Abstandsfuß zur Wand
    fuss = runde(fuss, 1.0)
    return modul(vorn, breite_raster(18), -60, r_kante=1.2, kehle_r=4, extra=fuss)

def handyfach():
    boden = rechteck(20, 44, -40, -36)
    wand = strich([(42, -38), (42, -8)], [2.0, 2.0])
    vorn = kehle(unary_union([boden, wand]), 3.0)
    m, p = modul(vorn, breite_raster(9), -40, r_kante=1.2, kehle_r=3)
    # Kabelschlitz durch den Boden, in x spitz (45°) -> ohne Stützen druckbar
    b = breite_raster(9); xc = b/2
    schlitz = Polygon([(xc - 9, 31), (xc - 3, 26), (xc + 3, 26), (xc + 9, 31), (xc + 3, 36), (xc - 3, 36)])
    m = m - prisma_z(schlitz, -45, -30)
    return m, p

def buegel():
    arm = strich([(22, 22), (40, 20), (54, 23.5), (62, 31), (63, 37)], [6.5, 5.4, 5.0, 5.0, 5.0])
    knauf = Point(63, 38.5).buffer(6.2, 64)
    return modul(unary_union([arm, knauf]), breite_raster(4), 10, r_kante=1.4, kehle_r=10)
