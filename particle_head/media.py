"""FFmpeg helpers: find it, probe a file, read raw frames, write the result."""
import re, shutil, subprocess
from dataclasses import dataclass


class UserError(Exception):
    """A problem the user can fix. Shown without a traceback."""


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg                       # bundled binary, so nothing to install by hand
    return imageio_ffmpeg.get_ffmpeg_exe()


@dataclass
class Info:
    path: str
    w: int
    h: int
    fps: float
    duration: float
    audio: bool
    hdr: bool


def probe(path):
    txt = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True,
                         text=True, errors="replace").stderr
    v = re.search(r"Stream .*Video:.*", txt)
    if not v:
        raise UserError(f"{path} has no video I can read. Try an MP4 or MOV straight from your phone.")
    line = v.group(0)
    w, h = map(int, re.search(r"[ ,](\d{2,5})x(\d{2,5})", line).groups())
    rot = re.search(r"rotation of (-?[\d.]+) degrees", txt)
    if rot and round(abs(float(rot.group(1)))) % 180 == 90:
        w, h = h, w                             # ffmpeg rotates the frames for us
    m = re.search(r"([\d.]+) fps", line) or re.search(r"([\d.]+) tbr", line)
    fps = float(m.group(1)) if m else 30.0
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", txt)
    dur = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else 0.0
    return Info(str(path), w, h, fps, dur, " Audio:" in txt,
                bool(re.search("arib-std-b67|smpte2084", line)))


def reader(info, size, fps, start=0.0, length=None, denoise=False, pix="rgb24"):
    """Start ffmpeg writing raw frames of `size` at a constant frame rate."""
    vf = []
    if info.hdr:                                # iPhone HDR would look washed out otherwise
        vf.append("zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,"
                  "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
    vf.append(f"fps={fps}")
    if denoise:
        vf.append("hqdn3d=3:2.5:7:6")
    vf.append(f"scale={size[0]}:{size[1]}:flags=bicubic")
    cmd = [ffmpeg(), "-v", "error", "-nostdin", "-ss", f"{start}", "-i", info.path]
    if length:
        cmd += ["-t", f"{length}"]
    cmd += ["-map", "0:v:0", "-vf", ",".join(vf), "-pix_fmt", pix, "-f", "rawvideo", "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size[0] * size[1] * 3)


def writer(path, size, fps, wav, crf=18, preset="fast"):
    # HEVC is not used: H.264 is what every phone and social app accepts.
    level = ["-maxrate", "90M", "-bufsize", "180M"] if size[0] * size[1] > 5e6 else []
    cmd = [ffmpeg(), "-y", "-v", "error", "-nostdin",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", f"{fps}", "-i", "-"]
    if wav:
        cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "256k"]
    cmd += ["-map", "0:v"] + (["-map", "1:a"] if wav else [])
    cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v", "libx264", "-preset", preset, "-crf", f"{crf}", *level,
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)
