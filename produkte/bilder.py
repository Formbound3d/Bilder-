import math, numpy as np
from ankommen import *; from knoten import *; from vorschau import render
from manifold3d import Manifold, CrossSection
G, O, H = "#3A3D45", "#E8632B", "#CDAE84"
# ---------- Ankommen ----------
l1, l2 = leiste(), leiste().translate((244,0,0))
mods = [haken().translate((18,0,0)), haken().translate((52,0,0)),
        schluesselleiste().translate((95,0,0)), ablage().translate((300,0,0))]
render([(l1,G),(l2,G)] + [(m,O) for m in mods], "vorschau/ankommen_montiert.png", elev=18, azim=62, groesse=(1800,1000))
for name, m in [("leiste", leiste()), ("haken", haken()), ("schluesselleiste", schluesselleiste()), ("ablage", ablage())]:
    render([(m, G if name=="leiste" else O)], f"vorschau/ankommen_{name}.png", elev=22, azim=55, groesse=(1000,800), rand=0.12)
render([(leiste(30),G),(haken().translate((5,0,0)),O)], "vorschau/ankommen_schnitt.png", elev=0, azim=0.01, groesse=(1000,1000), rand=0.1)
# ---------- Knoten: Einzelteile ----------
for phi in (130, 50, 90):
    m, a0, th = knoten(phi)
    render([(m,O)], f"vorschau/knoten_{phi}.png", elev=50, azim=-60, groesse=(1000,800), rand=0.12)
    render([(m,O)] + [(latte_in_tasche(a0,t,170),H) for t in th], f"vorschau/knoten_{phi}_latten.png", elev=50, azim=-60, groesse=(1000,800), rand=0.08)
# ---------- Rahmen unter der Schräge ----------
def ri(deg): return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
def platzieren(phi, mitte, u1, u2, vorn):
    """Knotenplatte so legen, dass Arm 1 entlang u1 und Arm 2 entlang u2 zeigt; vorn/hinten = Rahmenseite."""
    m, a0, th = knoten(phi)
    for gespiegelt in (False, True):
        mm = m.mirror((1,0,0)) if gespiegelt else m
        a1, a2 = ri(-90), ri(-90-phi if gespiegelt else -90+phi)
        A = np.column_stack([u1,u2]) @ np.linalg.inv(np.column_stack([a1,a2]))
        dA = round(np.linalg.det(A)); s = -dA
        if (s == 1) == vorn:
            c = -PLATTE if vorn else LATTE_T + PLATTE   # Y = s*z' + c
            T = [[A[0,0],A[0,1],0,mitte[0]],[0,0,s,c],[A[1,0],A[1,1],0,mitte[1]]]
            return mm.transform(T), a0
def latte(p, q, kurz_p, kurz_q):
    p, q = np.array(p, float), np.array(q, float); u = (q-p)/np.linalg.norm(q-p)
    a = p + u*(kurz_p+0.5); b = q - u*(kurz_q+0.5); L = np.linalg.norm(b-a)
    box = Manifold.cube((L, LATTE_T, LATTE_B)).translate((0,0,-LATTE_B/2))
    ang = math.degrees(math.atan2(u[1], u[0]))
    return box.rotate((0,-ang,0)).translate((a[0],0,a[1])), L
K, M, Z, VH = rahmen()
seiten = [("hinten_unten","hinten_oben"),("vorn_unten","vorn_oben"),("hinten_oben","vorn_oben"),("hinten_unten","vorn_unten")]
nachbarn = {n: [b if a==n else a for a,b in seiten if n in (a,b)] for n in M}
teile = []; r0s = {n: r0(K[n]) for n in M}; laengen = {}
for a,b in seiten:
    l, L = latte(M[a], M[b], r0s[a], r0s[b]); teile.append((l,H)); laengen[(a,b)] = round(L)
for n, phi in K.items():
    u = [ (np.array(M[x])-np.array(M[n]))/np.linalg.norm(np.array(M[x])-np.array(M[n])) for x in nachbarn[n]]
    ang = math.degrees(math.atan2(u[0][0]*u[1][1]-u[0][1]*u[1][0], u[0]@u[1]))
    if ang < 0: u = u[::-1]
    assert abs(abs(ang) - phi) < 0.5, (n, ang, phi)
    for vorn in (True, False):
        p, a0 = platzieren(phi, M[n], u[0], u[1], vorn); teile.append((p,O))
# Kollision Platten/Latten im Rahmen
latten = [t for t,c in teile if c==H]; platten = [t for t,c in teile if c==O]
kol = max((p^l).volume() for p in platten for l in latten)
print("Latten (mm, Mittenmaß-Rechnung):", laengen, "| Zuschnitt rahmen():", Z, "| max. Überschneidung Platte/Latte mm³:", round(kol,3))
# Dachschräge als dünne Fläche zur Orientierung
dach = Manifold.cube((900, 300, 6)).translate((-250,-140,0)).rotate((0,-40,0)).translate((0,0,M["hinten_oben"][1]+LATTE_B/2/math.cos(math.radians(40))+4))
render(teile, "vorschau/knoten_rahmen.png", elev=12, azim=-62, groesse=(1400,1400), rand=0.06)
# Anlage-Prüfung: jede Platte berührt (≤1,1 mm) mindestens zwei Latten
anlage = []
for p,_ in [t for t in teile if t[1]==O]:
    n = 0
    for l in latten:
        # Latte minimal vergrößern: Minkowski-Ersatz über Verschieben in 6 Richtungen
        nah = any((p ^ l.translate(v)).volume() > 1e-3 for v in [(1.1,0,0),(-1.1,0,0),(0,1.1,0),(0,-1.1,0),(0,0,1.1),(0,0,-1.1)])
        n += nah
    anlage.append(n)
print("Latten in Berührung je Platte:", anlage)
# Zwei Rahmen + Bodenbrett für das Gesamtbild
abstand = 600
szene = teile + [(t.translate((0,abstand,0)),c) for t,c in teile]  # Fachböden noch nicht konstruiert
render(szene, "vorschau/knoten_regal.png", elev=16, azim=-55, groesse=(1400,1400), rand=0.06)
