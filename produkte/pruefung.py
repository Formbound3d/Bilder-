"""Prüfwerkzeuge: ein Körper, Volumen, Druckbett, Überhang, schwebende Inseln je Schicht."""
import numpy as np, trimesh
from manifold3d import Manifold
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

def to_trimesh(m: Manifold) -> trimesh.Trimesh:
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3],
                           faces=np.asarray(mesh.tri_verts), process=True)

def auf_bett(m: Manifold) -> Manifold:
    lo, _ = m.bounding_box()[:3], None
    b = m.bounding_box()
    return m.translate((-(b[0]+b[3])/2, -(b[1]+b[4])/2, -b[2]))

def pruefe(name, m: Manifold, bett=(256, 256, 256), schicht=0.2):
    """m muss in Druckstellung liegen (Bett = z-Minimum)."""
    m = auf_bett(m)
    t = to_trimesh(m)
    b = m.bounding_box(); size = (b[3]-b[0], b[4]-b[1], b[5]-b[2])
    teile = len(m.decompose())
    # Überhang: Flächen, die steiler als 45° nach unten zeigen, nicht auf dem Bett
    n = t.face_normals; c = t.triangles_center
    ueber = (n[:, 2] < -np.cos(np.radians(45)) - 0.01) & (c[:, 2] > 0.05)
    ueber_flaeche = float(t.area_faces[ueber].sum())
    # Schwebende Inseln: jede Schicht muss auf der darunter aufliegen
    zs = np.arange(schicht/2, size[2], schicht)
    vorher = None; inseln = 0; max_bruecke = 0.0
    for z in zs:
        polys = []
        for comp in m.slice(float(z)).decompose():
            ringe = comp.to_polygons()
            ringe = sorted(ringe, key=lambda r: -abs(Polygon(r).area))
            polys.append(Polygon(ringe[0], ringe[1:]).buffer(0))
        cur = unary_union(polys) if polys else None
        if vorher is not None and cur is not None:
            for p in (cur.geoms if isinstance(cur, MultiPolygon) else [cur]):
                if p.intersection(vorher.buffer(0.3)).area < 1e-3:
                    inseln += 1
            # unterstützt? Fläche, die nicht über der vorigen Schicht liegt (Brücke/Überhang)
            frei = cur.difference(vorher.buffer(schicht))  # 45°-Regel: 0,2 mm Versatz je 0,2 mm
            if not frei.is_empty:
                for g in (frei.geoms if hasattr(frei, 'geoms') else [frei]):
                    if g.area > 1.0:
                        mrr = g.minimum_rotated_rectangle
                        xs, ys = mrr.exterior.coords.xy
                        kanten = sorted(np.hypot(np.diff(xs), np.diff(ys)))
                        max_bruecke = max(max_bruecke, kanten[1] if len(kanten) > 1 else 0)
        if cur is not None:
            vorher = cur
    ok_bett = all(s <= bb for s, bb in zip(size, bett))
    r = dict(teil=name, koerper=teile, volumen_cm3=round(m.volume()/1000, 1),
             gewicht_g=round(m.volume()/1000*1.27), geschlossen=bool(t.is_watertight),
             mass_mm=tuple(round(s, 1) for s in size), passt_bett=ok_bett,
             ueberhang_mm2=round(ueber_flaeche, 1), schwebende_inseln=inseln,
             groesste_freie_flaeche_mm=round(max_bruecke, 1))
    return r, t
