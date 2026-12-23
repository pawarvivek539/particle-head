#!/usr/bin/env bash
# ./run.sh my_video.mp4   |   ./run.sh inbox/
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; py="$here/.venv/bin/python"
if [ "$(uname -s)-$(uname -m)" = "Darwin-x86_64" ]; then
  echo "Sorry, Intel Macs are not supported: MediaPipe has no build for them."; exit 1
fi
stale() { [ ! -f "$here/.venv/.ready" ] || [ "$here/requirements.txt" -nt "$here/.venv/.ready" ]; }
if stale; then
  # one setup at a time, even with several terminals open
  lock="$here/.setup.lock"; told=""
  until mkdir "$lock" 2>/dev/null; do
    [ -n "$told" ] || echo "Another setup is running. Waiting... (if not, delete $lock)"; told=1; sleep 2
  done
  trap 'rmdir "$lock" 2>/dev/null || true' EXIT
fi
if stale; then
  echo "First run: setting up (a few minutes, only once)..."
  if command -v uv >/dev/null 2>&1; then
    uv venv -q --clear --python 3.12 "$here/.venv"
    uv pip install -q --python "$py" -r "$here/requirements.txt"
  else
    found=""
    for c in python3.12 python3.13 python3.14 python3; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(not (3,12) <= sys.version_info[:2] <= (3,14))'; then found="$c"; break; fi
    done
    if [ -z "$found" ]; then
      echo "Python 3.12 or newer is needed. The easiest fix is uv, which fetches it for you:"
      echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
      echo "Then open a new terminal and run this again."; exit 1
    fi
    "$found" -m venv --clear "$here/.venv" || { echo "Could not create the environment. On Ubuntu/Debian: sudo apt install python3-venv"; exit 1; }
    "$py" -m pip install -q --disable-pip-version-check -r "$here/requirements.txt"
  fi
  touch "$here/.venv/.ready"
fi
if [ -n "${lock:-}" ]; then rmdir "$lock"; trap - EXIT; fi
if [ $# -eq 0 ]; then echo "Usage: ./run.sh my_video.mp4     (add --preview for a quick look, --help for options)"; exit 1; fi
export PYTHONPATH="$here"
exec "$py" -m particle_head "$@" 2> >(grep -v -E '^(INFO|WARNING|[IWE][0-9]{4}) ?|^$' >&2)
