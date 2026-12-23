"""Bake assets/head.npz from the MakeHuman base mesh (CC0) and MediaPipe's
canonical face (Apache-2.0). Only needed if you want to change the head.

  python tools/bake_head.py <folder with base.obj, *.target, canonical_face_model.obj>
"""
import glob, os, sys, time
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

src = sys.argv[1]
rng = np.random.default_rng(7)
T0 = time.time()
def log(*a): print(f"[{time.time() - T0:5.1f}s]", *a, flush=True)

V, F, g = [], {}, None
for l in open(f"{src}/base.obj"):
    p = l.split()
    if not p: continue
    if p[0] == "v": V.append([float(x) for x in p[1:4]])
    elif p[0] == "g": g = p[1]
    elif p[0] == "f":
        i = [int(q.split("/")[0]) - 1 for q in p[1:]]
        F.setdefault(g, []).extend([[i[0], i[k], i[k + 1]] for k in range(1, len(i) - 1)])
V = np.array(V)
targets = glob.glob(f"{src}/*.target")
eth = [f for f in targets if "universal" not in f]
for f in targets:
    w = 1.0 if "universal" in f else 1.0 / len(eth)
    for l in open(f):
        p = l.split()
        if len(p) == 4 and p[0].isdigit(): V[int(p[0])] += w * np.array([float(x) for x in p[1:]])

body = np.array(F["body"]); eyes = np.array(F["helper-l-eye"] + F["helper-r-eye"])
V = (V - V[np.unique(eyes)].mean(0)) * 10.0          # centimetres, origin between the eyes
tri = np.concatenate([body, eyes])
is_eye = np.r_[np.zeros(len(body), bool), np.ones(len(eyes), bool)]
c = V[tri].mean(1)
keep = (c[:, 1] > -20.5) & (np.abs(c[:, 0]) < 12)
tri, is_eye = tri[keep], is_eye[keep]
log("triangles", len(tri), V[tri].reshape(-1, 3).min(0), V[tri].reshape(-1, 3).max(0))

a, b, d = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
nrm = np.cross(b - a, d - a); area = np.linalg.norm(nrm, axis=1)
n = 260_000
i = rng.choice(len(tri), n, p=area / area.sum())
r1, r2 = np.sqrt(rng.random(n))[:, None], rng.random(n)[:, None]
P = (1 - r1) * a[i] + r1 * (1 - r2) * b[i] + r1 * r2 * d[i]
N = nrm[i] / np.maximum(area[i], 1e-9)[:, None]; E = is_eye[i]

# keep only what some outside view can see (drops the mouth cavity and sockets)
vis = np.zeros(n, bool); res = 0.2
for az in np.linspace(0, 2 * np.pi, 12, endpoint=False):
    for el in (-0.5, 0.0, 0.5):
        v = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
        r = np.cross([0, 1, 0], v); r /= np.linalg.norm(r); u = np.cross(v, r)
        x = ((P @ r + 30) / res).astype(int); y = ((P @ u + 35) / res).astype(int); z = P @ v
        buf = np.full((400, 400), -1e9); np.maximum.at(buf, (y, x), z)
        m = np.max([np.roll(np.roll(buf, s, 0), t, 1) for s in (-1, 0, 1) for t in (-1, 0, 1)], 0)
        vis |= (z > m[y, x] - 0.45) & (N @ v > 0.15)
P, N, E = P[vis], N[vis], E[vis]
log("visible", round(float(vis.mean()), 3))

# even spacing: drop one of every pair that is too close
order = np.arange(len(P)); alive = np.ones(len(P), bool)
nb = cKDTree(P).query_ball_point(P, 0.15, workers=4)
for k in order:
    if alive[k]:
        q = np.array(nb[k]); alive[q[q > k]] = False
P, N, E = P[alive], N[alive], E[alive]
log("points", len(P))

# register the canonical MediaPipe face onto this head
C = np.array([[float(x) for x in l.split()[1:4]] for l in open(f"{src}/canonical_face_model.obj") if l.startswith("v ")])
front = P[(P[:, 2] > -7) & ~E]
nose = front[np.argmax(np.where((np.abs(front[:, 0]) < 1) & (front[:, 1] < 0) & (front[:, 1] > -7), front[:, 2], -99))]
def similarity(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, D, Vt = np.linalg.svd((A - ma).T @ (B - mb)); R = (U @ Vt).T
    s = D.sum() / ((A - ma) ** 2).sum()
    return s, R, mb - s * R @ ma
X = C - C[4] + nose                                   # vertex 4 is the nose tip
ft = cKDTree(front)
for _ in range(40):
    s, R, t = similarity(X, front[ft.query(X)[1]]); X = s * X @ R.T + t
log("rigid error cm", ft.query(X)[0].mean())
for sm in (200, 50, 10, 2):
    X = X + RBFInterpolator(X, front[ft.query(X)[1]] - X, smoothing=sm)(X)
log("warped error cm", ft.query(X)[0].mean())

o = rng.permutation(len(P))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "head.npz")
np.savez_compressed(out, points=P[o].astype("f4"), normals=N[o].astype("f4"), eye=E[o],
                    canonical=C.astype("f4"), face_on_head=X.astype("f4"))
log("saved", os.path.getsize(out) // 1024, "KB, canonical to head scale", similarity(C, X)[0])
