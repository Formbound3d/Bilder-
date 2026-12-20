import json
from ankommen import *
from pruefung import pruefe, to_trimesh
LIEGEND = [[1,0,0,0],[0,0,-1,0],[0,1,0,0]]   # Leiste auf dem Rücken (y -> Druck-z)
STEHEND = [[1,0,0,0],[0,1,0,0],[0,0,1,0]]    # Leiste aufrecht wie montiert
SEITE   = [[0,1,0,0],[0,0,1,0],[1,0,0,0]]    # Modul auf der Seite (x -> Druck-z)
teile = {"leiste": (leiste(), STEHEND), "haken": (haken(), SEITE),
         "schluesselleiste": (schluesselleiste(), SEITE), "ablage": (ablage(), SEITE)}
ergebnis = []
for name,(m,pose) in teile.items():
    r, t = pruefe(name, m.transform(pose)); ergebnis.append(r)
    to_trimesh(m.transform(pose)).export(f"stl/ankommen_{name}.stl")
    print(json.dumps(r, ensure_ascii=False))
# Montage: Modul von oben in die Nut senken, bei jedem Schritt auf Kollision prüfen
L = leiste()
for name in ("haken","schluesselleiste","ablage"):
    m = teile[name][0].translate((60,0,0))
    kollision = [dz for dz in [x*0.5 for x in range(0,81)] if (L ^ m.translate((0,0,dz))).volume() > 1e-3]
    belastet = (L ^ m.translate((0,0,-1.0))).volume()     # Zunge sitzt auf Nutboden
    tiefer = (L ^ m.translate((0,0,-1.5))).volume()
    print(name, "Kollision beim Einsetzen bei dz:", kollision[:5], "| aufgesetzt (−1 mm):", round(belastet,3), "| −1,5 mm überlappt:", round(tiefer,1))
json.dump(ergebnis, open("stl/ankommen_pruefung.json","w"), ensure_ascii=False, indent=1)
