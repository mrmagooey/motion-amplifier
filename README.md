# Motion Amplifier — Eulerian Video Magnification (CPU reference)

Amplifies subtle motion (e.g. breathing) in video using Eulerian Video
Magnification: a size-preserving Laplacian pyramid plus a streamable IIR
temporal band-pass.

> **This is a visualization tool, NOT a medical breathing monitor.** Do not
> rely on it for clinical or safety purposes.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Usage

```bash
.venv/bin/python realtime_evm.py INPUT OUTPUT [flags]
```

- `INPUT` — a video file path, or an `rtsp://` / `http://` URL.
- `OUTPUT` — output `.mp4` path.

Flags (defaults are a baby-breathing preset): `--low 0.2`, `--high 1.0`,
`--alpha 20`, `--levels 4`, `--lambda-c 16`, `--fps 0` (infer), `--luma`.

## Testing

```bash
.venv/bin/python -m pytest -v
```

## Architecture

Numeric primitives live behind `evm/backend.py` (numpy now). The algorithm
(`pyramid`, `filters`, `color`, `pipeline`) calls only that seam, so a future
PyTorch/CUDA Jetson backend and an NVENC RTSP-out sink can plug in without
rewriting the algorithm. See `docs/superpowers/specs/` for the full design.

## Manual verification (not in the automated suite)

Live RTSP input is faked in tests. To verify against a real camera:

```bash
.venv/bin/python realtime_evm.py rtsp://CAMERA_URL out.mp4 --fps 15
```
