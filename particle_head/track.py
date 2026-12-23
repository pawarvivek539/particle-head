"""Face, hand and person tracking, smoothed and saved so re-renders skip it."""
import hashlib, os, sys, urllib.request
from pathlib import Path
import numpy as np
from .media import UserError, reader

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://storage.googleapis.com/mediapipe-models/"
MODELS = {
    "face_landmarker.task": BASE + "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker.task": BASE + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "selfie_segmenter.tflite": BASE + "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
}
VERSION = 3
MATTE = 256
STABLE = [1, 4, 6, 10, 33, 133, 151, 168, 197, 234, 263, 362, 454, 127, 356, 67, 297, 98, 327]


def model(name):
    p = ROOT / "models" / name
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        print(f"  downloading {name}")
        tmp = p.with_suffix(".part")
        try:
            urllib.request.urlretrieve(MODELS[name], tmp)
        except OSError as e:
            raise UserError(f"Could not download {name} ({e}). Check your internet connection and run again.")
        os.replace(tmp, p)
    return str(p)


def one_euro(x, fps, mincut=1.2, beta=0.02, dcut=1.0):
    """One Euro filter run forwards and backwards: smooth, with no lag."""
    def run(x):
        def al(c): return 1 / (1 + fps / (2 * np.pi * c))
        y = np.empty_like(x); y[0] = x[0]; dx = np.zeros_like(x[0])
        for i in range(1, len(x)):
            dx = dx + al(dcut) * ((x[i] - y[i - 1]) * fps - dx)
            a = al(mincut + beta * np.abs(dx))
            y[i] = y[i - 1] + a * (x[i] - y[i - 1])
        return y
    x = np.asarray(x, "f8")
    return (run(x) + run(x[::-1])[::-1]) / 2


def fill(x, ok):
    """Hold through gaps by easing between the last and next good values."""
    x = np.array(x, "f8"); i = np.flatnonzero(ok)
    if len(i) == 0: return x
    f = x.reshape(len(x), -1)
    for k in range(f.shape[1]): f[:, k] = np.interp(np.arange(len(x)), i, f[i, k])
    return x


def umeyama(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, D, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = (U @ S @ Vt).T
    s = (D * np.diag(S)).sum() / ((A - ma) ** 2).sum()
    return s, R, mb - s * R @ ma


def track(info, fps, start, length, progress):
    """Raw per-frame detections at about 960 px, cached under .cache/."""
    st = os.stat(info.path)
    key = hashlib.sha1(f"{os.path.abspath(info.path)}|{st.st_size}|{st.st_mtime}|{fps}|{start}|{length}|{VERSION}".encode()).hexdigest()[:16]
    cache = ROOT / ".cache" / f"{key}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    k = 960 / max(info.w, info.h)
    size = (int(info.w * k) // 2 * 2, int(info.h * k) // 2 * 2)
    opt = lambda n: BaseOptions(model_asset_path=model(n))
    mode = vision.RunningMode.VIDEO
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=opt("face_landmarker.task"), running_mode=mode, num_faces=1,
        output_facial_transformation_matrixes=True))
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=opt("hand_landmarker.task"), running_mode=mode, num_hands=2,
        min_hand_detection_confidence=0.4, min_tracking_confidence=0.4))
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=opt("selfie_segmenter.tflite"), running_mode=mode, output_confidence_masks=True))

    F, R, H, HOK, FOK, M = [], [], [], [], [], []
    total = round((length or info.duration - start) * fps + 0.5)
    p = reader(info, size, fps, start, length)
    n = size[0] * size[1] * 3
    import cv2
    prev = None
    while len(raw := p.stdout.read(n)) == n:
        i = len(FOK); ts = int(i * 1000 / fps)
        img = np.frombuffer(raw, "u1").reshape(size[1], size[0], 3)
        im = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
        f = face.detect_for_video(im, ts)
        ok = bool(f.face_landmarks); FOK.append(ok)
        F.append([[q.x, q.y, q.z] for q in f.face_landmarks[0]] if ok else np.zeros((478, 3)))
        R.append(np.array(f.facial_transformation_matrixes[0])[:3, :3] if ok else np.eye(3))
        h = hand.detect_for_video(im, ts)
        hs = [np.array([[q.x, q.y, q.z] for q in x]) for x in h.hand_landmarks]
        # With two hands, stay on the one we were following; otherwise take the higher one.
        if hs:
            pick = min(hs, key=lambda a: np.hypot(*(a[9, :2] - prev))) if prev is not None else min(hs, key=lambda a: a[9, 1])
            prev = pick[9, :2]
        HOK.append(bool(hs)); H.append(pick if hs else np.zeros((21, 3)))
        m = np.squeeze(seg.segment_for_video(im, ts).confidence_masks[-1].numpy_view())
        M.append((cv2.resize(m, (MATTE, MATTE), interpolation=cv2.INTER_AREA) * 255).astype("u1"))
        progress("tracking", i + 1, total)
    p.stdout.close(); p.wait()
    if not FOK:
        raise UserError("No frames came out of that video. Is the file complete?")
    out = dict(face=np.array(F, "f4"), rot=np.array(R, "f4"), hand=np.array(H, "f4"),
               fok=np.array(FOK), hok=np.array(HOK), matte=np.array(M))
    cache.parent.mkdir(exist_ok=True); np.savez(cache, **out)
    return out


def analyse(raw, info, fps, canonical):
    """Turn detections into smooth control signals. Pixel units are source pixels."""
    n = len(raw["fok"]); fok, hok = raw["fok"], raw["hok"]
    if fok.mean() < 0.2:
        raise UserError("I could not see your face for most of the clip. Face the camera, with a light on your face.")
    asp = np.array([info.w, info.h, info.w], "f8")
    face = fill(raw["face"], fok) * asp
    # rotation: smooth as a quaternion-free 6D frame, then re-orthogonalise
    R = one_euro(fill(raw["rot"], fok).reshape(n, 9), fps, 1.5, 0.6).reshape(n, 3, 3)
    U, _, Vt = np.linalg.svd(R); R = U @ Vt

    # Face shape and expression in the head's own space (canonical centimetres)
    L = np.empty((n, 468, 3)); flip = np.array([1, -1, -1])
    for i in range(n):
        A = face[i, :468] * flip
        s, r, t = umeyama(A[STABLE], canonical[STABLE]); L[i] = s * A @ r.T + t
    yaw = np.degrees(np.arcsin(np.clip(R[:, 0, 2], -1, 1))); pitch = np.degrees(np.arcsin(np.clip(-R[:, 1, 2], -1, 1)))
    turned = np.hypot(yaw - np.median(yaw), pitch - np.median(pitch))
    frontal = fok & (turned <= np.percentile(turned[fok], 45))
    shape = np.median(L[frontal], 0)
    expr = one_euro((L - shape).reshape(n, -1), fps, 3.0, 0.5).reshape(n, 468, 3)
    expr *= np.exp(-(np.hypot(yaw, pitch) / 22) ** 2)[:, None, None]      # landmarks are guesses side-on
    expr = np.clip(expr, -1.6, 1.6)

    # Hand. Blips shorter than 0.12 s are detector noise.
    w = max(1, int(fps * 0.12)); seen = hok.copy(); e = np.flatnonzero(np.diff(np.r_[0, hok.astype(int), 0]))
    for a, b in zip(e[::2], e[1::2]):
        if b - a < w: seen[a:b] = False
    present = np.zeros(n)
    if seen.any():
        hand = fill(raw["hand"], seen) * asp
        hand = one_euro(hand.reshape(n, -1), fps, 3.5, 0.012 * 1920 / info.w).reshape(n, 21, 3)
        palm = np.linalg.norm(hand[:, 5] - hand[:, 0], axis=1) + np.linalg.norm(hand[:, 17] - hand[:, 0], axis=1)
        ratio = np.linalg.norm(hand[:, 4] - hand[:, 8], axis=1) / (palm / 2 + 1e-6)
        r = ratio[seen]; lo, hi = np.percentile(r, 8), np.percentile(r, 92)
        if hi - lo < 0.35: lo, hi = 0.25, 1.1                             # barely moved: use typical values
        lo, hi = lo + 0.08 * (hi - lo), hi - 0.12 * (hi - lo)
        x = np.clip((ratio - lo) / (hi - lo), 0, 1); openness = x * x * (3 - 2 * x)
        k = np.ones(max(3, int(fps * 0.16))); k /= len(k)
        present = np.convolve(seen.astype(float), k, "same").clip(0, 1)
        palm_xy = hand[:, [0, 5, 9, 17], :2].mean(1)
        vel = np.gradient(palm_xy, axis=0) * fps / palm[:, None] * 2      # palm lengths per second
        vel *= present[:, None]
    else:
        hand = np.zeros((n, 21, 3)); openness = np.zeros(n); vel = np.zeros((n, 2))
    lost = present < 0.05
    if lost.any(): openness = openness * np.where(lost, 0, 1)
    openness = one_euro(openness[:, None], fps, 4.0, 1.5)[:, 0]

    matte = raw["matte"]
    if seen.any():                                     # the person mask often misses fingers: add them back
        import cv2
        matte = matte.copy(); hh = max(8, round(MATTE * info.h / info.w)); q = MATTE / info.w
        for i in np.flatnonzero(present > .3):
            m = np.zeros((hh, MATTE), "u1"); p = np.round(hand[i, :, :2] * q * 16).astype(int)
            th = max(2, round(np.linalg.norm(hand[i, 5, :2] - hand[i, 17, :2]) * q * .25))
            for c in ([1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]):
                cv2.polylines(m, [p[c]], False, 255, th, cv2.LINE_AA, 4)
            cv2.fillPoly(m, [p[[0, 1, 5, 9, 13, 17]]], 255, cv2.LINE_AA, 4)
            matte[i] = np.maximum(matte[i], cv2.resize(m, (MATTE, MATTE), interpolation=cv2.INTER_AREA))
    centre = one_euro(face[:, [10, 152, 234, 454], :2].mean(1), fps, 1.0, 0.002)
    height = one_euro(np.linalg.norm(face[:, 10] - face[:, 152], axis=1)[:, None], fps, 0.6, 0.0)[:, 0]
    return dict(n=n, R=R, shape=shape, expr=expr, hand=hand, present=present, open=openness.clip(0, 1),
                vel=vel, centre=centre, face_h=height, matte=matte, yaw=yaw, pitch=pitch,
                has_hand=bool(seen.any()), fok=fok, hok=hok)
