"""The particles: a head-shaped cloud on springs that your hand can let go of.

Everything is in head centimetres, x right, y up, z towards the camera.
Seeded, so the same clip always gives the same result."""
from pathlib import Path
import numpy as np
from .track import ROOT, umeyama


def load_head():
    with np.load(ROOT / "assets" / "head.npz") as z:
        return {k: z[k] for k in z.files}


def _tps(X, D, Q, smooth):
    """Thin-plate (|r|) spline: carry displacement D at X over to the points Q."""
    k = lambda A, B: -np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1))
    n = len(X); P = np.c_[np.ones(n), X]
    M = np.block([[k(X, X) + smooth * np.eye(n), P], [P.T, np.zeros((4, 4))]])
    w = np.linalg.lstsq(M, np.r_[D, np.zeros((4, 3))], rcond=1e-10)[0]   # flat inputs are rank-deficient
    return np.concatenate([k(q, X) @ w[:n] + np.c_[np.ones(len(q)), q] @ w[n:] for q in np.array_split(Q, 20)])


class Head:
    """The baked head, reshaped to the person's own face."""

    def __init__(self, count, shape, likeness=1.0):
        h = load_head(); P, N = h["points"].astype("f8"), h["normals"].astype("f8")
        neck = np.hypot(P[:, 0], P[:, 2] + 9.5)
        keep = (P[:, 1] > -13.5) | (neck < 7.2)              # no shoulders
        P, N = P[keep], N[keep]
        self.rng = np.random.default_rng(11)
        if count > len(P):                                   # more dots than baked: jittered copies
            i = self.rng.integers(0, len(P), count - len(P))
            P = np.r_[P, P[i] + self.rng.normal(0, .07, (len(i), 3))]; N = np.r_[N, N[i]]
        P, N = P[:count].copy(), N[:count].copy()
        self.lm = h["face_on_head"].astype("f8"); C = h["canonical"].astype("f8")
        s, R, t = umeyama(C, self.lm); self.to_head = s * R
        # personal shape: how this face differs from the average one
        d = (shape - C) @ self.to_head.T * likeness
        d = np.clip(d - d.mean(0), -1.8, 1.8) * [1, 1, .3]      # depth from one camera is a guess
        anchors = P[(P[:, 2] < -9) | (P[:, 1] < -14) | (P[:, 1] > 8)][::max(1, len(P) // 400)][:160]
        P += _tps(np.r_[self.lm, anchors], np.r_[d, np.zeros_like(anchors)], P, 3.)
        self.lm = self.lm + d
        self.P, self.N, self.n = P, N, len(P)
        # which landmarks move each dot when the face moves
        self.near = np.empty((self.n, 4), int); self.nw = np.empty((self.n, 4))
        for a in np.array_split(np.arange(self.n), 40):
            q = np.sqrt(((P[a, None] - self.lm[None]) ** 2).sum(-1))
            j = np.argpartition(q, 4, 1)[:, :4]; r = np.take_along_axis(q, j, 1)
            w = 1 / (r + .15) ** 2
            self.near[a] = j; self.nw[a] = w / w.sum(1, keepdims=True) * np.exp(-(r.min(1, keepdims=True) / 1.6) ** 2)
        self.fade = np.clip((P[:, 1] + 20.5) / 6.5, 0, 1) ** 1.3
        self.feature = np.zeros(self.n)

    def pose(self, R, expr):
        d = expr @ self.to_head.T
        P = self.P + (d[self.near] * self.nw[..., None]).sum(1)
        piv = np.array([0, -4.0, -8.0])                      # turn about the skull, not the nose
        return (P - piv) @ R.T, self.N @ R.T

    def learn_features(self, frame, face_px, R):
        """Beard, brows, eyes: where the face is darker than its surroundings the
        dots burn brighter, which is what makes the cloud look like *you*."""
        import cv2
        g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype("f4")
        fh = np.linalg.norm(face_px[10, :2] - face_px[152, :2])
        A = (self.lm @ R.T)[:, :2] * [1, -1]; B = face_px[:468, :2]
        M, _ = cv2.estimateAffinePartial2D(A.astype("f4"), B.astype("f4"), ransacReprojThreshold=fh * .05)
        q = (self.P @ R.T)[:, :2] * [1, -1] @ M[:, :2].T + M[:, 2]
        q += _tps(np.c_[A @ M[:, :2].T + M[:, 2], np.zeros(468)] / fh,
                  np.c_[B - (A @ M[:, :2].T + M[:, 2]), np.zeros(468)],
                  np.c_[q, np.zeros(self.n)] / fh, .05)[:, :2]
        small = cv2.GaussianBlur(g, (0, 0), fh * .006); wide = cv2.GaussianBlur(g, (0, 0), fh * .16)
        dark = np.clip((wide - small) / (wide + 12), 0, .6) / .6
        x = q[:, 0].clip(0, g.shape[1] - 1).astype(int); y = q[:, 1].clip(0, g.shape[0] - 1).astype(int)
        r = np.sqrt(((self.P[:, None, :2] - self.lm[None, ::6, :2]) ** 2).sum(-1)).min(1)
        front = np.clip((self.N @ R.T)[:, 2] * 1.6, 0, 1) * np.exp(-(r / 1.3) ** 2) * (self.P[:, 2] > -6)
        self.feature = dark[y, x] * front


class Flow:
    """Divergence-free noise made of rotating sine waves: swirls, never clumps."""

    def __init__(self, rng, waves=7, lo=.16, hi=.62):
        k = rng.normal(size=(waves, 3)); k /= np.linalg.norm(k, axis=1, keepdims=True)
        mag = np.geomspace(lo, hi, waves)
        a = rng.normal(size=(waves, 3)); a = np.cross(a, k); a /= np.linalg.norm(a, axis=1, keepdims=True)
        self.k, self.a = (k * mag[:, None]).astype("f4"), (a * (mag[0] / mag[:, None]) ** .4).astype("f4")
        self.ph, self.w = rng.uniform(0, 6.28, waves).astype("f4"), rng.uniform(.5, 1.6, waves).astype("f4")

    def __call__(self, p, t):
        return np.sin(p.astype("f4") @ self.k.T + self.ph + self.w * t) @ self.a


class Sim:
    def __init__(self, head, fps, scattered=True):
        self.h, self.dt = head, 1 / fps
        rng = np.random.default_rng(3); n = head.n
        self.flow = Flow(rng)
        self.free = rng.random(n) ** 3.2                     # a few dots fly far, most stay near
        self.dir = rng.normal(size=(n, 3)); self.dir /= np.linalg.norm(self.dir, axis=1, keepdims=True)
        self.d = np.zeros((n, 3)); self.v = np.zeros((n, 3))
        self.t = 0.; self.prev = None; self.po = 0.; self.energy = 0.
        self.goal = None; self.mix = 0.
        self.scattered = scattered

    def gather(self, points):
        """Send every dot to a new shape (used for words)."""
        i = np.random.default_rng(5).permutation(self.h.n) % len(points)
        self.goal = points[i] + np.random.default_rng(6).normal(0, .035, (self.h.n, 3))

    def step(self, R, expr, o, wind, frame=0):
        T, N = self.h.pose(R, expr)
        if self.goal is not None:
            old = T * (1 - self.mix) + self.goal * self.mix
            self.mix = min(1., self.mix + self.dt / .55)
            m = self.mix * self.mix * (3 - 2 * self.mix); self.mix_s = m
            T = T * (1 - m) + self.goal * m
            if self.prev is not None: self.d += (self.prev - T)   # keep dots where they are; springs do the travel
            self.prev = T.copy(); o = 0.; wind = np.zeros(2)
        if self.scattered:                                   # open on a cloud that falls into a face
            self.scattered = False
            u = self.free[:, None]
            self.d = N * (1 + 7 * u) + self.dir * (1.5 + 8 * u) + self.flow(T, 0) * 2.2
            self.v = self.flow(T + self.d, 0) * 6; self.energy = 1.
        dt, u = self.dt, self.free[:, None]
        if self.prev is not None and self.goal is None:      # loose dots do not follow head turns
            self.d -= (T - self.prev) * (o * (.25 + .75 * u))
        self.prev = T.copy()
        burst = max(0., o - self.po); self.po = o
        self.v += (N * (9 + 20 * u) + self.dir * (4 + 17 * u)) * burst
        w = np.hypot(*wind); gust = np.clip((w - 3.2) / 5, 0, 1)      # a quick swipe is wind
        k = (1 - o) ** 2 * (52 + 60 * (1 - u)) * (1 - gust) + o * (1.1 + 15 * (1 - u) ** 4)
        c = 2 * np.sqrt(k) * .80 + 1.5 * o + .5 * gust
        p = T + self.d
        acc = -k * self.d - c * self.v
        amt = o * (15 + 20 * u) + gust * 45
        far = np.linalg.norm(self.d, axis=1, keepdims=True)
        acc += self.flow(p, self.t) * (amt + (1 - o) * 26 * np.clip(far / 3, 0, 1))
        if gust > 0:
            acc += np.r_[np.array([wind[0], -wind[1]]) / w, .25] * gust * (150 + 260 * u)
        self.v += acc * dt; self.d += self.v * dt; self.t += dt
        speed = np.linalg.norm(self.v, axis=1)
        e = max(o, float(np.clip(speed.mean() / 16, 0, 1)))
        self.energy += (e - self.energy) * (1 - np.exp(-dt * (14 if e > self.energy else 3.2)))
        self.gust = float(gust)
        away = np.clip(far[:, 0] / 2.5, 0, 1)
        return (T + self.d), N, away, speed


def words(text, width, height):
    """Points on a line of text, centred, in the same units as the head."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(font_path(), 200); lines = text.split("|")
    im = Image.new("L", (4000, 260 * len(lines) + 80)); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines): d.text((2000, 40 + 260 * i), l, 255, font, anchor="ma")
    ys, xs = np.nonzero(np.array(im) > 128)
    s = min(width / (np.ptp(xs) + 1), height / (np.ptp(ys) + 1))
    i = np.random.default_rng(8).permutation(len(xs))[:60000]
    x, y = xs[i] + np.random.default_rng(9).random(len(i)), ys[i] + np.random.default_rng(10).random(len(i))
    return np.c_[(x - (xs.min() + xs.max()) / 2) * s, -(y - (ys.min() + ys.max()) / 2) * s, np.zeros(len(i))]


def font_path():
    import matplotlib
    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")
