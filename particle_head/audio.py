"""Ambience made from your movement. No samples, so nothing to license."""
import subprocess, wave
import numpy as np
from .media import ffmpeg

SR = 48000


def smooth_noise(n, rng, lo, hi):
    """Band-limited noise through the FFT."""
    f = np.fft.rfftfreq(n, 1 / SR); X = np.fft.rfft(rng.normal(size=n))
    X *= np.exp(-(np.log2(np.maximum(f, 1) / np.sqrt(lo * hi)) / (np.log2(hi / lo) / 2)) ** 2)
    y = np.fft.irfft(X, n); return y / (np.abs(y).max() + 1e-9)


def reverb(x, rng, secs=2.8, wet=.32):
    n = int(secs * SR); t = np.arange(n) / SR; out = []
    for ch in range(2):
        ir = rng.normal(size=n) * np.exp(-t * 2.4); N = 1 << int(np.ceil(np.log2(x.shape[1] + n)))
        F = np.fft.rfft(ir, N); f = np.fft.rfftfreq(N, 1 / SR); F *= 1 / (1 + (f / 3200) ** 2)
        y = np.fft.irfft(np.fft.rfft(x[ch], N) * F, N)[:x.shape[1]]
        out.append(x[ch] + wet * y / (np.sqrt((ir ** 2).sum()) + 1e-9) * 1.6)
    return np.array(out)


def ambience(secs, fps, openness, energy, gust, yaw, pan=-.35):
    n = int(secs * SR); t = np.arange(n) / SR; rng = np.random.default_rng(4)
    at = lambda a: np.interp(t, np.arange(len(a)) / fps, a)
    o, e, g, y = at(openness), at(energy), at(gust), at(yaw)
    out = np.zeros((2, n))
    def add(x, p=0.): out[0] += x * np.sqrt((1 - p) / 2 * 1.0) * 1.41; out[1] += x * np.sqrt((1 + p) / 2) * 1.41
    # drone in D: slow beating saws, opens up with the hand
    for f, a, p in ((36.7, .30, 0), (73.4, .20, -.3), (110.1, .11, .4), (146.9, .07, -.5), (220.3, .035, .5), (174.6, .04, .2)):
        for det in (-.0022, .0019):
            ph = 2 * np.pi * f * (1 + det) * t + rng.uniform(0, 6)
            x = np.sin(ph) + (.25 + .5 * e) * np.sin(2 * ph) / 2 + (.1 + .55 * e) * np.sin(3 * ph) / 3
            add(x * a * .42 * (.75 + .25 * np.sin(2 * np.pi * t * .11 + f)), p)
    add(smooth_noise(n, rng, 120, 700) * .05, .2); add(smooth_noise(n, rng, 120, 700) * .05, -.2)
    # turning the head moves air
    turn = np.clip(np.abs(np.gradient(y) * SR) / 160, 0, 1)
    add(smooth_noise(n, rng, 260, 1300) * turn * .22, pan)
    # loose particles: thousands of tiny glassy grains
    gr = np.zeros((2, n + SR)); scale = np.array([587.3, 698.5, 880, 1046.5, 1174.7, 1396.9, 1760, 2093, 2349.3])
    k = 0.
    while k < secs - .05:
        d = np.interp(k, np.arange(len(energy)) / fps, energy)
        if d > .06:
            f = rng.choice(scale) * rng.choice([1, 2, 2]); L = int(SR * rng.uniform(.05, .22)); q = np.arange(L) / SR
            s = np.sin(2 * np.pi * f * q) * np.exp(-q * rng.uniform(18, 45)) * rng.uniform(.2, 1) * d * .055
            i, p = int(k * SR), rng.uniform(-.9, .6)
            gr[0, i:i + L] += s * (1 - p) / 2 * 1.6; gr[1, i:i + L] += s * (1 + p) / 2 * 1.6
        k += rng.exponential(.012 + .09 * (1 - d))
    out += gr[:, :n]
    add(smooth_noise(n, rng, 1800, 7000) * e ** 1.5 * .06, pan)
    add(smooth_noise(n, rng, 300, 2600) * g * .65, pan)                       # swipe
    # events: hand opens = hit, hand closes = particles sucked back in
    for i in events(openness, fps):
        s = i[1] / fps
        if i[0] == "open": hit(out, s, rng, pan)
        else: suck(out, s, rng, pan)
    out = reverb(out, rng)
    f = np.minimum(1, np.minimum(t / .05, (secs - t) / .35)).clip(0, 1)
    return master(out * f)


def events(o, fps):
    ev, state = [], o[0] > .5
    for i, v in enumerate(o):
        if not state and v > .5: ev.append(("open", i)); state = True
        elif state and v < .35: ev.append(("close", i)); state = False
    return ev


def put(out, x, at, p=0., gain=1.):
    i = int(at * SR); a = max(0, -i); i = max(0, i); L = min(len(x) - a, out.shape[1] - i)
    if L <= 0: return
    x = x[a:a + L] * gain; out[0, i:i + L] += x * np.sqrt((1 - p) / 2) * 1.41; out[1, i:i + L] += x * np.sqrt((1 + p) / 2) * 1.41


def hit(out, s, rng, pan=0., gain=1.):
    t = np.arange(int(2.4 * SR)) / SR
    sub = np.sin(2 * np.pi * (38 * t + 62 * (1 - np.exp(-t * 16)) / 16)) * np.exp(-t * 2.6) * np.minimum(1, t / .003)
    air = smooth_noise(len(t), rng, 500, 5200) * np.exp(-t * 5.5) * np.minimum(1, t / .004)
    crack = smooth_noise(len(t), rng, 2400, 11000) * np.exp(-t * 38)
    put(out, np.tanh(sub * 1.6) * .62, s, 0, gain); put(out, air * .34, s, pan, gain); put(out, crack * .3, s, pan, gain)


def suck(out, s, rng, pan=0., gain=1.):
    t = np.arange(int(.62 * SR)) / SR; u = t / t[-1]
    x = smooth_noise(len(t), rng, 500, 4200) * u ** 2.6 * .42 + np.sin(2 * np.pi * (160 * t + 420 * t * t)) * u ** 3 * .10
    x *= np.minimum(1, (1 - u) / .03); put(out, x, s - .28, pan, gain)
    q = np.arange(int(.35 * SR)) / SR
    put(out, np.sin(2 * np.pi * (62 * q)) * np.exp(-q * 13) * .5 * np.minimum(1, q / .004), s + .33, 0, gain)


def master(x, peak=.89, rms=.13):
    F = np.fft.rfft(x, axis=1); f = np.fft.rfftfreq(x.shape[1], 1 / SR); F *= 1 / (1 + (24 / np.maximum(f, 1)) ** 4)
    x = np.fft.irfft(F, x.shape[1], axis=1)
    x *= rms / (np.sqrt((x ** 2).mean()) + 1e-9)
    return np.tanh(x * 1.15) / np.tanh(1.15) * peak


def original(info, start, secs):
    raw = subprocess.run([ffmpeg(), "-v", "error", "-nostdin", "-ss", str(start), "-t", str(secs), "-i", info.path, "-vn",
                          "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, "f4").reshape(-1, 2).T.astype("f8"); n = int(secs * SR)
    return np.pad(x[:, :n], ((0, 0), (0, max(0, n - x.shape[1]))))


def save(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((x.T.clip(-1, 1) * 32767).astype("<i2").tobytes())
