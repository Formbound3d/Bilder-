"""Baut alle Teile von Ankommen v2, prüft Druckbarkeit, Montage, Rastung und Riegel.
Ergebnisse: stl/v2/*.stl (Druckstellung), stl/v2/gebrauch/*.npz (Gebrauchslage), stl/v2/pruefung.json"""
import json, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from manifold3d import Manifold, Mesh
import ankommen2 as A
from pruefung import pruefe, to_trimesh

STEHEND = [[1,0,0,0],[0,1,0,0],[0,0,1,0]]
SEITE = [[0,1,0,0],[0,0,1,0],[1,0,0,0]]
OUT = "stl/v2"; GEB = OUT + "/gebrauch"
os.makedirs(GEB, exist_ok=True)

BAU = {"leiste": lambda: (A.leiste(), None), "kleiderhaken": A.kleiderhaken, "doppelhaken": A.doppelhaken,
       "schluessel_punkt": A.schluessel_punkt, "schluessel_bogen": A.schluessel_bogen,
       "schluessel_clip": lambda: A.schluessel_clip()[0], "ablage": A.ablage, "postfach": A.postfach,
       "handyfach": A.handyfach, "buegel": A.buegel}

def speichern(name, m):
    t = m.to_mesh()
    np.savez(f"{GEB}/{name}.npz", v=np.asarray(t.vert_properties)[:, :3], f=np.asarray(t.tri_verts))

def laden(name):
    d = np.load(f"{GEB}/{name}.npz")
    return Manifold(Mesh(vert_properties=d["v"].astype(np.float32), tri_verts=d["f"].astype(np.uint32)))

def bauen(name):
    if os.path.exists(f"{GEB}/{name}.npz") and "--neu" not in sys.argv:
        return name
    m, _ = BAU[name]()
    speichern(name, m)
    return name

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(bauen, BAU))
    teile = {n: laden(n) for n in BAU}
    ergebnis = {}
    for n, m in teile.items():
        pose = STEHEND if n == "leiste" else SEITE
        r, t = pruefe(n, m.transform(pose))
        to_trimesh(m.transform(pose)).export(f"{OUT}/ankommen_{n}.stl")
        ergebnis[n] = r
        print(json.dumps(r, ensure_ascii=False))

    # ---- Montage: Modul im Raster (x0 = 10*m + 0,5) von oben einsetzen ----
    L = teile["leiste"]
    mont = {}
    for n, m in teile.items():
        if n == "leiste": continue
        b = m.bounding_box(); w = b[3] - b[0]
        x0 = 0.5 + A.RASTER*((A.L_LEISTE - w)//2//A.RASTER)
        mm = m.translate((x0, 0, 0))
        # Weg: 30 mm angehoben von vorn an die Wand schieben, dann absenken
        weg = [(0, y, 30) for y in np.arange(30, -0.01, -0.5)] + [(0, 0, dz) for dz in np.arange(30, -0.01, -0.5)]
        kolli = [p for p in weg if (L ^ mm.translate(p)).volume() > 1e-3]
        aufgesetzt = (L ^ mm.translate((0, 0, -1.0))).volume()
        # Rastung: Modul maximal nach vorn (Zunge an Lippe, +1 mm) und seitlich schieben
        vorn = [round((L ^ mm.translate((dx, 1.0, 0))).volume(), 2) for dx in (-3, -1.5, 1.5, 3)]
        vorn_spiel = (L ^ mm.translate((0, 1.0, 0))).volume()
        nach_vorn_zu_weit = (L ^ mm.translate((0, 1.6, 0))).volume()
        mont[n] = dict(x0=x0, kollision_beim_einsetzen=kolli, aufgesetzt_bei_minus1mm=round(aufgesetzt, 3),
                       ruhelage_vorn_1mm_frei=vorn_spiel < 1e-3, zunge_stoesst_bei_1_6mm=nach_vorn_zu_weit > 1e-3,
                       seitlich_geschoben_ueberlappung_mm3=vorn)
        print(n, mont[n])
    ergebnis["montage"] = mont
    json.dump(ergebnis, open(f"{OUT}/pruefung.json", "w"), ensure_ascii=False, indent=1)
