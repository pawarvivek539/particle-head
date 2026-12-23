"""python -m particle_head video.mp4 [more videos or folders]"""
import argparse, os, sys, tempfile, time
from pathlib import Path
os.environ.setdefault("GLOG_minloglevel", "3"); os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from . import __version__
from .media import UserError, probe, reader, writer
from .track import ROOT, analyse, track

VIDEO = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}


def progress(name, i, n):
    n = max(n, i)
    if i == 1: progress.t = time.time()
    if not sys.stdout.isatty() and i % max(1, n // 4) and i != n: return
    eta = (time.time() - progress.t) / i * (n - i); w = 28; f = int(w * i / n)
    print(f"\r  {name:<9} {'█' * f}{'░' * (w - f)} {100 * i // n:3d}%  {f'{eta:.0f}s left' if i < n else 'done':<10}", end="", flush=True)


def colour(s):
    s = s.lstrip("#")
    if len(s) != 6 or any(c not in "0123456789abcdefABCDEF" for c in s):
        raise argparse.ArgumentTypeError("use a hex colour such as #C8F000")
    c = np.array([int(s[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def layout(info, a, fmt, size, W=None):
    """Where the footage and the particle head sit on the canvas."""
    w, h = info.w, info.h; f, fh = np.median(a["centre"], 0), np.median(a["face_h"])
    shown = a["present"] > .5
    hx = a["hand"][shown][:, :, 0] if shown.any() else np.array([[f[0]]])
    if fmt == "vertical" and w > h:                         # landscape clip: head above, person below
        H = size * 16 // 9; footage = .62 * H; z = footage / h; cw = size / z
        x0 = np.clip((min(f[0] - .75 * fh, np.percentile(hx, 5)) + max(f[0] + .75 * fh, np.percentile(hx, 95))) / 2 - cw / 2, 0, w - cw)
        return dict(size=(size, H), zoom=z, off=(-x0 * z, H - footage), centre=(size * .5, H * .245), ppc=.33 * H / 27, fade=(.37, .56))
    z = size / min(w, h); W, H = int(round(w * z / 2)) * 2, int(round(h * z / 2)) * 2
    if w >= h:                                              # beside the person, on the emptier side
        lo = min(f[0] - .62 * fh, np.percentile(hx, 6)); hi = max(f[0] + .62 * fh, np.percentile(hx, 94))
        left = lo >= w - hi; room = max(lo if left else w - hi, .28 * w)
        cx = room * .5 if left else w - room * .5
        ppc = min(.70 * h / 27, room * .80 / 17)
        return dict(size=(W, H), zoom=z, off=(0, 0), centre=(cx * z, .46 * H), ppc=ppc * z, fade=(0, 0))
    top = f[1] - .95 * fh                                   # vertical clip: above the person if there is room
    ppc = max(min(.8 * top / 27, .5 * w / 17), .24 * h / 27)
    side = f[0] if top > .3 * h else (w * .27 if f[0] > w / 2 else w * .73)
    return dict(size=(W, H), zoom=z, off=(0, 0), centre=(side * z, max(ppc * 15, top * .5) * z), ppc=ppc * z, fade=(0, 0))


def brightness(head, N, away, e, sim):
    rim = (1 - np.abs(N[:, 2])).clip(0, 1) ** 2.6
    front = np.where(N[:, 2] > 0, 1., .16)
    calm = (.20 + 1.25 * rim + 1.5 * head.feature) * front * head.fade
    loose = (.075 + .34 * sim.free) * np.where(N[:, 2] > 0, 1, .55) + .22 * rim * front
    L = calm * (1 - away) + loose * away * (.35 + .65 * head.fade)
    if sim.goal is not None: L = L * (1 - sim.mix_s) + .62 * sim.mix_s
    return L * (1 + .45 * e)


def caption(text, size):
    from PIL import Image, ImageDraw, ImageFont
    from .sim import font_path
    W, H = size; fs = int(min(W * .055, H * .06)); im = Image.new("RGBA", size); d = ImageDraw.Draw(im)
    f = ImageFont.truetype(font_path(), fs)
    while d.textlength(text, f) > W * .86 and fs > 12: fs -= 2; f = ImageFont.truetype(font_path(), fs)
    y = int(H * (.74 if H > W else .90))                    # clear of the Reels buttons and title bar
    d.text((W / 2, y), text, (255, 255, 255, 255), f, anchor="mm", stroke_width=max(2, fs // 14), stroke_fill=(0, 0, 0, 190))
    a = np.array(im).astype("f4"); a[..., :3] *= a[..., 3:] / 255
    return a.astype("u1")


def prepare(path, args):
    info = probe(path); fps = args.fps or info.fps
    fps = min((24, 25, 30, 50, 60), key=lambda f: abs(f - fps)) if not args.fps else fps
    start = args.start; secs = min(args.length or 1e9, info.duration - start)
    if args.preview: secs = min(secs, 3)
    if secs <= .2: raise UserError("Nothing to render: --start is past the end of the clip.")
    if info.duration > 90 and not args.length:
        print("  note: long clip. Add --length 15 to render only the first 15 seconds.")
    from .sim import Head, Sim, load_head
    raw = track(info, fps, start, secs, progress)
    a = analyse(raw, info, fps, load_head()["canonical"])
    if not a["has_hand"]:
        print("\n  note: no hand found, so the head will stay whole. Keep your whole palm in frame.")
    head = Head(args.particles, a["shape"])
    turned = np.hypot(a["yaw"], a["pitch"]) + 60 * a["open"] + 1e3 * ~a["fok"]; i = int(np.argmin(turned))
    k = min(1, 1280 / max(info.w, info.h)); s = (int(info.w * k), int(info.h * k))
    p = reader(info, s, fps, start + i / fps, 2 / fps); b = p.stdout.read(s[0] * s[1] * 3); p.kill(); p.wait()
    if len(b) == s[0] * s[1] * 3:
        head.learn_features(np.frombuffer(b, "u1").reshape(s[1], s[0], 3),
                            raw["face"][i].astype("f8") * [s[0], s[1], s[0]], a["R"][i])
    return info, fps, start, a["n"] / fps, a, head, Sim(head, fps)


def render(path, args):
    t0 = time.time(); print(f"\n{Path(path).name}")
    info, fps, start, secs, a, head, sim = prepare(path, args)
    from .render import Renderer
    from .sim import words
    from . import audio
    size = args.size or min(info.w, info.h)
    if args.format == "vertical" and info.w > info.h: size = args.size or min(2160, info.h)
    if args.preview: size //= 2
    lay = layout(info, a, args.format, size // 2 * 2); W, H = lay["size"]
    src = (int(info.w * min(1, lay["zoom"])) // 2 * 2, int(info.h * min(1, lay["zoom"])) // 2 * 2)
    zoom = lay["zoom"] * info.w / src[0]
    r = Renderer((W, H), src, head.n, args.color, caption(args.caption, (W, H)) if args.caption else None)
    # soft person mask, steadied over time
    M = a["matte"].astype("f4"); M = (np.roll(M, 1, 0) + 2 * M + np.roll(M, -1, 0)) / 4 if len(M) > 2 else M
    out = ROOT / "out"; out.mkdir(exist_ok=True)
    dst = Path(args.output) if args.output else out / f"{Path(path).stem}_particle{'_preview' if args.preview else ''}.mp4"
    log = dict(energy=[], gust=[]); n = a["n"]
    with tempfile.TemporaryDirectory() as tmp:
        vid = Path(tmp) / "v.mp4"
        rd = reader(info, src, fps, start, secs, denoise=not args.no_denoise)
        wr = writer(vid, (W, H), fps, None, args.crf)
        N = src[0] * src[1] * 3; last = None
        try:
            for i in range(n):
                b = rd.stdout.read(N)
                if len(b) == N: last = b
                elif last is None: raise UserError("FFmpeg could not decode this video.")
                if args.end_text and i == max(0, n - int(1.9 * fps)):
                    sim.gather(words(args.end_text, .9 * min(W, 2 * lay["centre"][0]) / lay["ppc"], 14))
                o = float(a["open"][i])
                pos, nrm, away, _ = sim.step(a["R"][i], a["expr"][i], o, a["vel"][i] * a["present"][i])
                e = sim.energy; log["energy"].append(e); log["gust"].append(sim.gust)
                img = r.frame(last, M[i].astype("u1").tobytes(), pos, brightness(head, nrm, away, e, sim), away,
                              centre=lay["centre"], ppc=lay["ppc"], energy=e, time=i / fps, idx=i, zoom=zoom, off=lay["off"],
                              hand=None if args.no_skeleton else a["hand"][i] * (src[0] / info.w), present=a["present"][i],
                              openness=o, dim=args.dim, fade=lay["fade"])
                wr.stdin.write(img.tobytes()); progress("rendering", i + 1, n)
        finally:
            rd.kill(); rd.wait(); wr.stdin.close()
            if wr.wait(): raise UserError("FFmpeg could not write the video. Is the disk full?")
        snd = None
        if args.sound != "none" and (args.sound != "original" or info.audio):
            amb = audio.ambience(secs, fps, a["open"], np.array(log["energy"]), np.array(log["gust"]), a["yaw"]) if args.sound != "original" else 0
            org = audio.original(info, start, secs) if info.audio and args.sound != "ambience" else 0
            x = amb * (.75 if np.ndim(org) else 1) + org; x = x / max(1, np.abs(x).max() / .95)
            snd = Path(tmp) / "a.wav"; audio.save(snd, x)
        from .media import ffmpeg
        import subprocess
        dst.parent.mkdir(parents=True, exist_ok=True)
        cmd = [ffmpeg(), "-y", "-v", "error", "-nostdin", "-i", str(vid)] + (["-i", str(snd), "-c:a", "aac", "-b:a", "256k"] if snd else [])
        if subprocess.run(cmd + ["-c:v", "copy", "-movflags", "+faststart", str(dst)]).returncode:
            raise UserError(f"Could not write {dst}")
    print(f"\n  BOOM. {dst}  ({W}x{H}, {fps:g} fps, took {time.time() - t0:.0f}s)")
    return dst


def main():
    p = argparse.ArgumentParser(prog="run.sh", description="Your head as thousands of particles, controlled by your hand.")
    p.add_argument("inputs", nargs="+", help="videos, or folders of videos")
    p.add_argument("--preview", action="store_true", help="first 3 seconds at half size")
    p.add_argument("--color", type=colour, default=colour("#C8F000"), metavar="HEX", help="particle colour (default #C8F000)")
    p.add_argument("--particles", type=int, default=34000, metavar="N", help="default 34000")
    p.add_argument("--format", choices=["source", "vertical"], default="source", help="vertical = 9:16 from a landscape clip, head above you")
    p.add_argument("--size", type=int, metavar="PX", help="short side in pixels: 1080, 2160 (default: same as your clip)")
    p.add_argument("--fps", type=float, help="default: same as your clip")
    p.add_argument("--start", type=float, default=0, metavar="S"); p.add_argument("--length", type=float, metavar="S")
    p.add_argument("--sound", choices=["mix", "ambience", "original", "none"], default="mix", help="mix = your audio + ambience made from your movement")
    p.add_argument("--no-skeleton", action="store_true", help="hide the hand lines")
    p.add_argument("--caption", metavar="TEXT"); p.add_argument("--end-text", metavar="TEXT", help="the particles spell this at the end; | starts a new line")
    p.add_argument("--dim", type=float, default=1., metavar="0-1", help="how dark the room gets (default 1)")
    p.add_argument("--no-denoise", action="store_true"); p.add_argument("--crf", type=int, default=18, help="quality, lower is better (default 18)")
    p.add_argument("-o", "--output", help="output file (single input only)"); p.add_argument("--version", action="version", version=__version__)
    args = p.parse_args()
    if not 2000 <= args.particles <= 200000: p.error("--particles must be between 2000 and 200000")
    files = []
    for x in args.inputs:
        x = Path(x).expanduser()
        if x.is_dir(): files += sorted(f for f in x.iterdir() if f.suffix.lower() in VIDEO and not f.name.startswith("."))
        elif x.exists(): files.append(x)
        else: sys.exit(f"Not found: {x}")
    if not files: sys.exit("No videos in there. Drop an MP4 or MOV in and run again.")
    if args.output and len(files) > 1: p.error("--output works with one video at a time")
    bad = 0
    for f in files:
        try: render(f, args)
        except UserError as e: bad += 1; print(f"\n  {f.name}: {e}")
        except KeyboardInterrupt: sys.exit("\nStopped.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
