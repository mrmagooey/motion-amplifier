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

## Jetson (CUDA / NVENC) pipeline

`evm_jetson.py` runs the same EVM on a Jetson Orin Nano Super (JetPack 6.x):
NVDEC decode → EVM on the GPU (torch) → NVENC encode to a file.

> Still a visualization tool, NOT a medical breathing monitor.

### Install (on the Jetson)

```bash
# torch: NVIDIA Jetson wheel for JetPack 6.x (NOT pip's torch)
#   see https://developer.nvidia.com/embedded/downloads
sudo apt-get install -y python3-gi gstreamer1.0-tools \
    gstreamer1.0-plugins-good gstreamer1.0-plugins-bad
python3 -m pip install -r requirements-jetson.txt
```

### Usage

```bash
python3 evm_jetson.py INPUT OUTPUT [flags]
# INPUT: file path or rtsp://|http:// URL ; OUTPUT: .mp4/.mkv
# flags: --low --high --alpha --levels --lambda-c --fps (as CPU tool)
#        --half (fp16) --luma --codec h264|h265 (output) --input-codec h264|h265
#        --bitrate --device cuda|cpu
```

Exit codes: 0 ok; 1 source open; 2 invalid params; 3 sink/IO; 4 environment
unavailable (no CUDA / missing GStreamer elements).

### On-device verification checklist (not in the automated suite)

The hardware path (NVDEC/NVENC, fp16-on-GPU) can only be verified on the Jetson:

1. `python3 -c "import torch; print(torch.cuda.is_available())"` → `True`.
2. `gst-inspect-1.0 nvv4l2decoder` and `nvv4l2h265enc` resolve.
3. File path: `python3 evm_jetson.py baby.mp4 out.mp4 --codec h265` →
   `out.mp4` plays and shows magnified breathing.
4. RTSP path: `python3 evm_jetson.py rtsp://CAM out.mp4 --fps 15`.
5. Throughput: time a 4K clip; watch `tegrastats`. Compare `--half` vs fp32
   and `--luma` for bandwidth headroom.
6. Confirm the decoded frames arrive as exactly height×width×3 BGR bytes with no row-stride padding (the source does `np.frombuffer(...).reshape(h, w, 3)`; stride-padded rows would raise or corrupt the image). The pipeline forces `video/x-raw,format=BGR` right before appsink to ensure this — verify the output colors are correct (not channel-swapped).
7. Confirm the NVENC file sink surfaces encode errors: `release()` waits on the bus for EOS *or* ERROR; if an ERROR arrives it is currently consumed without raising — watch `gst` logs / verify the output file is complete and not silently truncated.
8. For high-latency RTSP cameras, confirm the 5-second preroll/pull timeout in the source is long enough; increase it if a valid stream times out.
9. At non-integer frame rates (23.976 / 29.97 fps) the sink rounds framerate to an integer (`int(round(fps))`), which can introduce slight A/V timing drift — verify acceptable or pass an explicit `--fps`.

### RTSP-out (serve the magnified stream)

Pass an `rtsp://` URL as OUTPUT to serve the magnified video as a pullable
RTSP stream (NVENC) instead of writing a file:

```bash
python3 evm_jetson.py rtsp://CAMERA rtsp://0.0.0.0:8554/evm --codec h265
# clients then pull from rtsp://<jetson-ip>:8554/evm
```

The port and mount come from the OUTPUT URL (default port 8554); the host part
is informational (the server binds all interfaces). Needs the GStreamer RTSP
server packages (see `requirements-jetson.txt`).

#### On-device verification checklist (RTSP-out)

The serving path runs only on the Jetson:

1. Start with an `rtsp://0.0.0.0:8554/evm` output; pull `rtsp://<jetson-ip>:8554/evm`
   in VLC/ffplay and confirm magnified motion.
2. Connect a client **after** start: frames are dropped until the first client
   connects (real-time, no buffering), then the stream begins.
3. Disconnect and reconnect a client: the magnifier must not crash; the stream
   resumes on reconnect (a non-OK push clears the appsrc slot until then).
4. Two simultaneous clients (shared factory) both receive the stream.
5. Confirm the server thread serves continuously (GLib main loop on a
   thread-default context); verify the chosen port is free (a bind failure
   surfaces in the server thread, not at construction).
6. Watch `tegrastats`; compare latency/bitrate vs the file-output path.

> Architecture note: this build uses an appsink/appsrc bridge with one CPU hop
> per frame (Approach A). A zero-copy DMABUF/NVMM path is the planned follow-on
> optimization (see `docs/superpowers/specs/2026-06-23-jetson-cuda-evm-design.md`).
