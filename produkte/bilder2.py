"""Vorschaubilder Ankommen v2: Wandszene, Einzelteile, Detailschnitte."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly
from PIL import Image
from manifold3d import Manifold
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.ops import unary_union
import ankommen2 as A
from pruefe_ankommen2 import laden
from vorschau import render

OUT = "vorschau/v2"; os.makedirs(OUT, exist_ok=True)
GRAPHIT, ORANGE, SAND, KALK = "#2A2C33", "#E8632B", "#E9E4DA", "#F3F2EE"
INK = "#17181D"

def zuschneiden(datei, pad=0.05, bg=(243, 242, 238)):
    im = Image.open(datei).convert("RGB"); a = np.asarray(im).astype(int)
    maske = (np.abs(a - np.array(bg)).sum(-1) > 12)
    ys, xs = np.where(maske)
    if len(xs) == 0: return
    w, h = xs.max()-xs.min(), ys.max()-ys.min(); p = int(max(w, h)*pad)
    im.crop((max(xs.min()-p, 0), max(ys.min()-p, 0), min(xs.max()+p, im.width), min(ys.max()+p, im.height))).save(datei)

T = {n: laden(n) for n in ["leiste", "kleiderhaken", "doppelhaken", "schluessel_punkt", "schluessel_bogen",
                           "schluessel_clip", "ablage", "postfach", "handyfach", "buegel",
                           "endkappe", "stift"]}

def setze(name, raster_pos, x_leiste, z_leiste):
    return T[name].translate((x_leiste + 0.5 + A.RASTER*raster_pos, 0, z_leiste))

# ---------- 1. Wandszene ----------
def wand():
    obj = []
    obj.append((Manifold.cube((540, 6, 400)).translate((-30, -6, -300)), "#E3DFD6"))
    for xl in (0, 240):
        obj.append((T["leiste"].translate((xl, 0, 0)), GRAPHIT))
        obj.append((T["leiste"].translate((xl, 0, -190)), GRAPHIT))
    # Blick von vorn: großes x erscheint links
    oben = [("kleiderhaken", 44, ORANGE), ("kleiderhaken", 40, ORANGE), ("doppelhaken", 36, ORANGE),
            ("buegel", 29, GRAPHIT), ("ablage", 4, ORANGE)]
    unten = [("postfach", 24, ORANGE), ("schluessel_punkt", 21, ORANGE), ("schluessel_punkt", 19, ORANGE),
             ("schluessel_bogen", 17, GRAPHIT), ("schluessel_clip", 14, ORANGE), ("handyfach", 3, GRAPHIT)]
    for z in (0, -190):
        obj.append((T["endkappe"].translate((0, 0, z)), GRAPHIT))
        obj.append((T["endkappe"].mirror((1, 0, 0)).translate((480, 0, z)), GRAPHIT))
    for n, k, c in oben: obj.append((setze(n, k, 0, 0), c))
    for n, k, c in unten: obj.append((setze(n, k, 0, -190), c))
    render(obj, f"{OUT}/wand.png", elev=12, azim=70, groesse=(2000, 1400), rand=0.03)
    zuschneiden(f"{OUT}/wand.png", pad=0.02)

def schluessel_reihe():
    L = T["leiste"] ^ Manifold.cube((120, 40, 100)).translate((0, -5, -30))
    obj = [(L, GRAPHIT)]
    for n, k, c in [("schluessel_punkt", 9, ORANGE), ("schluessel_punkt", 7, ORANGE),
                    ("schluessel_bogen", 5, GRAPHIT), ("schluessel_clip", 1, ORANGE)]:
        obj.append((setze(n, k, 0, 0), c))
    render(obj, f"{OUT}/schluessel_reihe.png", elev=16, azim=66, groesse=(1800, 1100), rand=0.05)
    zuschneiden(f"{OUT}/schluessel_reihe.png")

# ---------- 2. Einzelteile ----------
def einzel():
    for n, m in T.items():
        if n == "stift": continue
        c = GRAPHIT if n == "leiste" else ORANGE
        stueck = m if n != "leiste" else m ^ Manifold.cube((80, 40, 100)).translate((0, -5, -30))
        az = 64 if n != "leiste" else 50
        render([(stueck, c)], f"{OUT}/{n}.png", elev=18, azim=az, groesse=(1200, 1000), rand=0.06)
        zuschneiden(f"{OUT}/{n}.png")
    # Leiste mit eingehängtem Schlüsselclip, Nahansicht der Rastrippen
    L = T["leiste"] ^ Manifold.cube((60, 40, 100)).translate((0, -5, -30))
    k = T["schluessel_punkt"].translate((20.5, 0, 0))
    render([(L, GRAPHIT), (k, ORANGE)], f"{OUT}/raster_nah.png", elev=32, azim=28, groesse=(1400, 1100), rand=0.06)
    zuschneiden(f"{OUT}/raster_nah.png")

# ---------- 3. Schnitte (2D) ----------
def flaechen(m, z=None, x=None):
    if z is not None:
        polys = m.slice(z).to_polygons()
    else:  # Schnitt bei x: Profil (y,z)
        polys = m.transform([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, -x]]).slice(0.0).to_polygons()
    return [np.asarray(p) for p in polys]

def zeichne(ax, polys, farbe, lw=1.2):
    # gerade/ungerade Füllung über Pfad mit Löchern
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    verts, codes = [], []
    for p in polys:
        verts += list(p) + [p[0]]; codes += [Path.MOVETO] + [Path.LINETO]*(len(p)-1) + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=farbe, edgecolor=INK, lw=lw))

def stil(ax):
    ax.set_aspect("equal"); ax.axis("off")

def schnitt_raster():
    """Draufsicht-Schnitt bei z = 30: Rippen der Leiste in den V-Nuten des Moduls."""
    L = T["leiste"]; k = T["kleiderhaken"].translate((40.5, 0, 0))
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
    zeichne(ax, flaechen(L, z=30), GRAPHIT); zeichne(ax, flaechen(k, z=30), ORANGE)
    ax.set_xlim(22, 78); ax.set_ylim(-1, 29); stil(ax)
    ax.annotate("Rastrippe der Leiste\nalle 10 mm", (35, 19.6), (30, 25), fontsize=15, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), ha="center")
    ax.annotate("V-Nut im Modul\n0,4 mm Luft", (55.6, 20.9), (69, 25), fontsize=15, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8), ha="center")
    ax.text(39, 8, "Zunge 6 mm\nin Nut 8 mm", fontsize=15, color=INK, ha="right", va="center")
    ax.text(23.5, 1.6, "Rücken der Leiste, an der Wand verschraubt", fontsize=15, color="white", va="center")
    fig.savefig(f"{OUT}/schnitt_raster.png", bbox_inches="tight", facecolor=KALK); plt.close(fig)

def stoss():
    """Leistenstoß auseinandergezogen: Endkappe – Leiste – Stift – Leiste (kurze Leisten mit Stiftlöchern)."""
    L = A.leiste(60)
    st = T["stift"].transform([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]]).translate((60 + 6, A.STIFT_YZ[0], A.STIFT_YZ[1] - 0.15))
    k = T["endkappe"].translate((-22, 0, 0))
    render([(L, GRAPHIT), (L.translate((90, 0, 0)), GRAPHIT), (st, ORANGE), (k, ORANGE)],
           f"{OUT}/stoss.png", elev=20, azim=35, groesse=(1600, 1000), rand=0.05)
    zuschneiden(f"{OUT}/stoss.png")

def schnitt_seite():
    """Seitenschnitt durch eine Rippe (x = 45): Zunge, Nut, Lippe, Rippe, Platte."""
    L = T["leiste"]; k = T["kleiderhaken"].translate((40.5, 0, 0))
    fig, ax = plt.subplots(figsize=(6, 7), dpi=200)
    zeichne(ax, flaechen(L, x=45.0), GRAPHIT); zeichne(ax, flaechen(k, x=45.0), ORANGE)
    ax.set_xlim(-3, 70); ax.set_ylim(-24, 56); stil(ax)
    fig.savefig(f"{OUT}/schnitt_seite.png", bbox_inches="tight", facecolor=KALK); plt.close(fig)

def profil_bild(name, profil, notizen, xlim, ylim, datei, extra=None):
    fig, ax = plt.subplots(figsize=(6, 5), dpi=200)
    geoms = profil.geoms if isinstance(profil, MultiPolygon) else [profil]
    for g in geoms:
        ax.add_patch(MPoly(np.asarray(g.exterior.coords), closed=True, facecolor=ORANGE, edgecolor=INK, lw=1.2))
    for (xy, txt, pos) in notizen:
        ax.annotate(txt, xy, pos, fontsize=15, color=INK, ha="center",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    if extra: extra(ax)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); stil(ax)
    fig.savefig(f"{OUT}/{datei}.png", bbox_inches="tight", facecolor=KALK); plt.close(fig)

def profile():
    _, p = A.kleiderhaken()
    profil_bild("kleiderhaken", p, [((29.0, 17.5), "Kehle R 8\nan der Wurzel", (14, -10)),
                                    ((52, 35.4), "Auflage R ≈ 6:\nkein Knick im Aufhänger", (56, -10)),
                                    ((61.8, 52), "Knauf R 5,6", (70, 58))],
                (0, 80), (-14, 62), "profil_kleiderhaken")
    # Bogen v2 (Umriss) gegen v3 (gefüllt)
    _, p3 = A.schluessel_bogen()
    alt = unary_union([A.strich([(22, 24), (34, 20), (46, 22), (52, 30), (52.5, 39)], [3.8, 3.2, 3.0, 3.0, 2.8], glatt=False),
                       Point(52, 41.5).buffer(3.8, 64)])
    def v2(ax):
        ax.plot(*np.asarray(alt.exterior.coords).T, ls="--", color=INK, lw=1.2)
        ax.annotate("v2: 6 mm, Polygonzug", (46, 18.6), (40, 4), fontsize=15, color=INK, ha="center",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
        ax.annotate("v3: 8 mm im Bogen,\nKreisbogen R 10", (47.3, 25.2), (66, 34), fontsize=15, color=INK, ha="left",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
        ax.annotate("Kugel R 4,7", (49, 44.7), (62, 52), fontsize=15, color=INK, ha="left",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    profil_bild("bogen", p3, [], (0, 90), (-2, 60), "profil_bogen", v2)
    (m, p), haken, riegel = A.schluessel_clip()
    def spalt(ax):
        ax.annotate("Riegel 1,4 mm\nfedert nach innen", (34, 44.6), (22, 58), fontsize=15, color=INK, ha="center",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
        ax.annotate("Spalt 0,8 mm:\nRing (≥ 1,2 mm) bleibt drin", (46.1, 41.6), (60, 52), fontsize=15, color=INK,
                    ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
        ax.annotate("Nase sperrt\nnach oben", (46.5, 44.3), (63, 40), fontsize=15, color=INK, ha="center",
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    profil_bild("clip", p, [], (0, 72), (14, 62), "profil_clip", spalt)

if __name__ == "__main__":
    import sys
    was = sys.argv[1:] or ["wand", "einzel", "schnitte", "profile"]
    if "schnitte" in was: schnitt_raster(); schnitt_seite()
    if "profile" in was: profile()
    if "einzel" in was: einzel()
    if "wand" in was: wand()
    if "reihe" in was or not sys.argv[1:]: schluessel_reihe()
    if "stoss" in was or not sys.argv[1:]: stoss()
