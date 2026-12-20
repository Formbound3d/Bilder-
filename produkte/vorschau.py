"""Vorschaubilder: eigener Z-Puffer-Rasterer (orthografisch) mit Kantenlinien."""
import numpy as np
from PIL import Image, ImageFilter
from matplotlib.colors import to_rgb
from pruefung import to_trimesh

def _kamera(elev, azim):
    e, a = np.radians(elev), np.radians(azim)
    blick = -np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])  # Kamera -> Szene
    rechts = np.cross(blick, [0, 0, 1.0]); rechts /= np.linalg.norm(rechts)
    oben = np.cross(rechts, blick)
    return blick, rechts, oben

LETZTE = {}
KANTE_COS = np.cos(np.radians(38))

def render(objekte, datei, elev=25, azim=60, groesse=(1600, 1000), hintergrund="#F3F2EE", rand=0.08, ss=2):
    W, H = groesse[0]*ss, groesse[1]*ss
    blick, rechts, oben = _kamera(elev, azim)
    licht = -blick*0.5 + np.array([-0.3, 0.2, 0.9]); licht /= np.linalg.norm(licht)
    tris, cols, nids = [], [], []
    for k, (m, farbe) in enumerate(objekte):
        t = to_trimesh(m)
        n = t.face_normals
        hell = 0.42 + 0.58*np.clip(n @ licht, 0, 1) + 0.12*np.clip(-(n @ blick), 0, 1)
        c = np.clip(np.array(to_rgb(farbe))[None]*hell[:, None], 0, 1)
        tris.append(t.triangles); cols.append(c); nids.append(np.full(len(n), k))
        nids[-1] = np.stack([nids[-1], n[:, 0], n[:, 1], n[:, 2]], 1)
    tris = np.concatenate(tris); cols = np.concatenate(cols); nids = np.concatenate(nids)
    P = np.stack([tris @ rechts, tris @ oben, tris @ blick], -1)  # (n,3,3)
    lo = P[..., :2].reshape(-1, 2).min(0); hi = P[..., :2].reshape(-1, 2).max(0)
    skala = min(W*(1-2*rand)/(hi[0]-lo[0]), H*(1-2*rand)/(hi[1]-lo[1]))
    mitte = (lo+hi)/2
    px = (P[..., 0]-mitte[0])*skala + W/2; py = H/2 - (P[..., 1]-mitte[1])*skala; pz = P[..., 2]
    zbuf = np.full((H, W), np.inf); bild = np.zeros((H, W, 3)); idbuf = np.full((H, W), -1)
    for i in range(len(tris)):
        x, y, z = px[i], py[i], pz[i]
        x0, x1 = int(max(np.floor(x.min()), 0)), int(min(np.ceil(x.max()), W-1))
        y0, y1 = int(max(np.floor(y.min()), 0)), int(min(np.ceil(y.max()), H-1))
        if x1 < x0 or y1 < y0: continue
        gx, gy = np.meshgrid(np.arange(x0, x1+1)+0.5, np.arange(y0, y1+1)+0.5)
        d = (y[1]-y[2])*(x[0]-x[2]) + (x[2]-x[1])*(y[0]-y[2])
        if abs(d) < 1e-12: continue
        l0 = ((y[1]-y[2])*(gx-x[2]) + (x[2]-x[1])*(gy-y[2]))/d
        l1 = ((y[2]-y[0])*(gx-x[2]) + (x[0]-x[2])*(gy-y[2]))/d
        l2 = 1-l0-l1
        inn = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not inn.any(): continue
        zz = l0*z[0]+l1*z[1]+l2*z[2]
        sub = zbuf[y0:y1+1, x0:x1+1]
        neu = inn & (zz < sub - 1e-4)
        sub[neu] = zz[neu]
        bild[y0:y1+1, x0:x1+1][neu] = cols[i]
        idbuf[y0:y1+1, x0:x1+1][neu] = i
    LETZTE.update(skala=skala, mitte=mitte, W=W, H=H, rechts=rechts, oben=oben, blick=blick, zbuf=zbuf.copy(), idbuf=idbuf.copy(), ntri=[len(t) for t in tris] if False else None)
    leer = ~np.isfinite(zbuf)
    bild[leer] = to_rgb(hintergrund)
    # Kanten: Wechsel von Objekt/Flächenrichtung oder Tiefensprung
    key = np.where(leer, -1, idbuf)
    nk = np.zeros((H, W, 4)); nk[~leer] = nids[idbuf[~leer]]
    kante = np.zeros((H, W), bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = nk[:H-dy, :W-dx]; b = nk[dy:, dx:]
        za = zbuf[:H-dy, :W-dx]; zb = zbuf[dy:, dx:]
        dot = (a[..., 1:]*b[..., 1:]).sum(-1)
        diff = (a[..., 0] != b[..., 0]) | (dot < KANTE_COS) | (np.abs(np.nan_to_num(za-zb, posinf=1e9, neginf=1e9)) > 2.0/skala*3)
        diff &= ~(leer[:H-dy, :W-dx] & leer[dy:, dx:])
        kante[:H-dy, :W-dx] |= diff
    kante = np.array(Image.fromarray((kante*255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 0
    bild[kante] = bild[kante]*0.35 + np.array(to_rgb("#17181D"))*0.65*0.6
    img = Image.fromarray((np.clip(bild, 0, 1)*255).astype(np.uint8)).resize(groesse, Image.LANCZOS)
    img.save(datei)
