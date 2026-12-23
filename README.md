# particle-head

Turn a normal video of yourself into this: your head as 34,000 glowing particles, controlled by your hand.

![demo](assets/demo.gif)

Pinch and the particles snap into a sharp head. Open your hand and they burst. Turn your head and it turns with you. Swipe fast and you blow them away.

No green screen, no paid software, no account. Your video never leaves your computer.

## Run it

```bash
git clone https://github.com/pawarvivek539/particle-head
cd particle-head
./run.sh my_video.mp4
```

On Windows, use `run.bat my_video.mp4`.

The result is saved as `out/my_video_particle.mp4`, at the same size and frame rate as your clip. 4K 60 fps works.

The first run sets everything up, which takes a few minutes. You need Git and either [uv](https://docs.astral.sh/uv/) or Python 3.12 to 3.14. FFmpeg is included if you don't have it.

**Several videos:** drop them in `inbox/` and run `./run.sh inbox/`.

## Film a good clip

- Put the camera on something steady. Keep your face and your **whole hand** in frame.
- Leave empty space on one side of you. The head goes there.
- Use one light on your face and keep the room fairly dark.
- Ten seconds is plenty. This works well: start with your hand open, pinch, turn your head left and right, open your hand, pinch, then swipe.
- "Open" means the distance between your **thumb and index finger**.

## Options

| Option | What it does |
| --- | --- |
| `--preview` | First 3 seconds at half size, to check quickly |
| `--color "#00D0FF"` | Particle colour |
| `--format vertical` | 9:16 for Reels and Shorts from a landscape clip, with the head above you |
| `--end-text "IT'S FREE"` | The particles spell this at the end. `\|` starts a new line |
| `--caption "text"` | Text on screen, clear of the app buttons |
| `--sound ambience` | `mix` (default) is your audio plus ambience made from your movement. Also `original` or `none` |
| `--particles 60000` | More or fewer dots |
| `--no-skeleton` | Hide the hand lines |
| `--dim 0.5` | How dark the room gets, 0 to 1 |
| `--start 2 --length 10` | Use part of the clip, in seconds |
| `--size 1080` | Short side in pixels, for a smaller and faster render |

## If something goes wrong

| Problem | Fix |
| --- | --- |
| "I could not see your face" | Face the camera, add light, and check nothing covers your face |
| The head never bursts | Keep the whole hand in frame, and spread thumb and index wide at least once |
| It is slow | Use `--size 1080`. Tracking is saved, so a second render of the same clip is faster |
| "No OpenGL 3.3 available" on Linux | `sudo apt install libegl1 libgl1-mesa-dri` |
| `permission denied: ./run.sh` | `bash run.sh my_video.mp4` |
| Intel Mac | Not supported, because MediaPipe has no build for it |

## Tested on

macOS 26 on Apple Silicon. The Windows and Linux scripts are written but not tested yet. If you try one, please open an issue and say how it went.

## How it works

1. [MediaPipe](https://ai.google.dev/edge/mediapipe) finds your face, hand and outline in every frame. The tracking is smoothed forwards and backwards, so it is steady with no lag.
2. A 3D head is reshaped to your face, and dots burn brighter where your brows, eyes and beard are.
3. Each dot sits on a spring. Opening your hand loosens the springs and lets a swirling current take over.
4. The GPU grades your video, uses the cloud to light you and the room, and draws the dots with bloom.
5. The ambience is generated from the same hand signal, so there are no samples to license.

## Licences

- Code: [MIT](LICENSE)
- Head shape: made from the [MakeHuman](https://github.com/makehumancommunity/makehuman) base mesh, released as [CC0](https://creativecommons.org/publicdomain/zero/1.0/)
- Face landmark layout and downloaded models: Google MediaPipe, [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

`tools/bake_head.py` rebuilds the head file if you want to use a different one. It also needs `scipy`.
