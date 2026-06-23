# Jetson CUDA EVM — Design

**Date:** 2026-06-23
**Status:** Approved for implementation
**Depends on:** the CPU reference EVM (`docs/superpowers/specs/2026-06-22-motion-amplifier-evm-design.md`), now on `master`.

## Purpose

Port the Eulerian Video Magnification pipeline to the NVIDIA Jetson Orin Nano
Super so decode, the EVM compute, and encode all run on hardware blocks
(NVDEC, CUDA, NVENC) instead of the CPU — the path to real-time 4K. This
realizes the `evm.backend` seam's promise: a torch/CUDA implementation of the
same algorithm, plus GStreamer hardware-codec I/O, with **no rewrite of the
verified EVM math**.

This component is built **blind**: the development machine is x86 with no
GPU, no torch, and no GStreamer, so the CUDA/NVDEC/NVENC paths cannot run or be
verified here. The design maximizes what *is* verifiable on x86 (the torch
backend's correctness on CPU; GStreamer pipeline-string construction) and
explicitly marks the hardware path as device-only, with an on-device manual
verification checklist.

This remains a **visualization tool, not a medical breathing monitor** — the
disclaimer carries over to the new CLI and README.

## Target environment (pinned)

- **Board:** Jetson Orin Nano Super.
- **Stack:** JetPack 6.x — L4T r36, Ubuntu 22.04, CUDA 12.x.
- **Codecs:** GStreamer `nvv4l2decoder` (NVDEC), `nvv4l2h264enc` / `nvv4l2h265enc`
  (NVENC), `nvvidconv` for NVMM↔system-memory and format conversion.
- **torch:** the NVIDIA torch-for-Jetson wheel (JetPack 6.x / CUDA 12.x build),
  **not** PyPI torch.
- **GStreamer Python:** `python3-gi` + the L4T BSP plugin set.

Where behavior is JetPack-version-sensitive (element names, NVMM caps), the
spec and code comments flag it.

## Scope

**In scope:**
- Backend seam expansion + dependency injection (refactor of existing modules).
- `evm/backend_torch.py` — torch/CUDA backend implementing the full seam, with
  `--half` (fp16) support.
- GStreamer I/O conforming to the existing Source/Sink protocols:
  - `GstFileSource` (NVDEC decode of a local file),
  - `GstRtspSource` (NVDEC decode of an `rtsp://`/`http://` stream),
  - `GstNvencFileSink` (NVENC encode to `.mp4`/`.mkv`).
- `evm_jetson.py` CLI (separate entry point).
- Tests: CPU-torch parity, cross-backend parity, pipeline-string builders,
  injected-backend integration; device-gated skips for the hardware path.

**Out of scope (separate later components):**
- Self-hosted NVENC **RTSP-out** server (the magnified stream as a pullable
  RTSP feed). This component ends at NVENC-to-file; the RTSP-out sink swaps in
  later behind the same Sink protocol.
- **Zero-copy DMABUF / NVMM** end-to-end path (see Approach below) — documented
  as the planned follow-on optimization, not built now.
- ONVIF virtual-camera wrapping for ingest back into UniFi Protect.
- Live webcam capture / on-screen display.

## Approach (chosen): `appsink`/`appsrc` bridge with a CPU hop

GStreamer decodes (NVDEC) → `appsink` delivers each frame to Python as a BGR
numpy array → the torch backend uploads it to a CUDA tensor → EVM on the GPU →
download to numpy → `appsrc` → NVENC encodes to file. One GPU↔CPU `memcpy` per
frame each way — cheap relative to the decode/EVM/encode work being offloaded,
and by far the most robust path to bring up blind. It reuses the existing
`EVMProcessor` unchanged and keeps the verified math in Python.

**Rejected for now:** (B) zero-copy DMABUF/NVMM (bandwidth-optimal but the
hardest thing to write blind — JetPack-specific NvBufSurface APIs, fragile
colorspace handling, essentially untestable until on-device); (C) a custom
CUDA GStreamer element (even more specialized; buries the tested algorithm in
plugin glue). B is the documented follow-on once A is measured on-device.

## Architecture

### 1. Backend seam expansion + injection

The current seam (`to_float/to_uint8/zeros_like/reduce/expand`) is insufficient
for a torch swap: algorithm modules still use numpy-only idioms that break on
torch tensors — `color.py` uses `bgr[..., ::-1]` (negative-step slicing,
unsupported in torch), `np.linalg.inv`, `np.ascontiguousarray`; `filters.py`
and `pipeline.py` call `.copy()` (numpy; torch needs `.clone()`).

Changes:
1. **Expand the seam.** `evm/backend.py` (numpy) additionally owns
   `bgr_to_yiq(img)`, `yiq_to_bgr(img)`, and `copy(img)`. The `color.py`
   conversion logic moves behind the backend. Idioms identical on both
   libraries stay inline: `+ - *`, integer/ellipsis indexing, `x[..., 1] = 0`,
   `.shape[:2]`, basic slicing.
2. **Inject the backend** instead of importing the module:
   - `pyramid.build_laplacian(img, levels, backend=numpy_backend)`
   - `pyramid.reconstruct(pyr, backend=numpy_backend)`
   - `filters.IIRBandpass(low_hz, high_hz, fps, backend=numpy_backend)`
   - `pipeline.EVMProcessor(config, fps, frame_size, backend=numpy_backend)`
     threads `backend` into the pyramid/filter/color calls.
   All default to the numpy backend, so **every existing test passes unchanged**
   (the 29-test suite is the regression gate).
3. **Selector.** `evm/backends.py` (or a function in `evm/__init__.py`):
   `get_backend(name)` → `"numpy"` (default module) or `"torch"`
   (`TorchBackend` instance). The torch import is lazy so x86 imports work.

### 2. Torch/CUDA backend (`evm/backend_torch.py`)

Class-based (carries device + dtype state):

- `TorchBackend(device="cuda", half=False)`; `dtype = float16 if half else float32`.
  YIQ matrices built once as `(device, dtype)` tensors.
- `to_float(uint8_numpy) -> tensor` — the **upload** point: numpy `HxWx3` uint8
  → CUDA tensor, `/255`, cast to dtype.
- `to_uint8(tensor) -> uint8_numpy` — the **download** point: clamp [0,1],
  `*255`, → CPU numpy uint8 for the NVENC `appsrc`.
- `reduce(img)` / `expand(img, size)` — `torch.nn.functional`: a fixed 5×5
  Gaussian via `conv2d` (groups=3, `reflect` pad) for blur; `interpolate(...,
  size=exact, mode="bilinear")` for resize. `expand` uses the exact `(H,W)`
  target → size-preservation invariant holds. Internally converts to `NCHW` for
  these ops only; the **public tensor layout is `HxWxC`** to match numpy so the
  shared inline ops behave identically.
- `bgr_to_yiq` / `yiq_to_bgr` — channel reorder via `img[..., [2,1,0]]` (not
  negative slicing), then `img @ matrix.T` on-device.
- `copy(img)` → `img.clone()`; `zeros_like(img)` → `torch.zeros_like(img)`.

**Parity target:** torch backend on **CPU** (float32) matches numpy on the
existing properties — α=0 reconstruction-identity holds *exactly* (telescoping
sum, backend-independent); cross-backend numpy-vs-torch agreement within a
documented tolerance (cv2 blur/resize ≠ conv2d/interpolate, so "close", not
bit-exact).

### 3. GStreamer I/O (`evm/io/gst_sources.py`, `evm/io/gst_sinks.py`)

Conform to the existing protocols (Source: `read()->frame|None`, `fps`,
`size`, `release()`, context manager; Sink: `write(frame)`, `release()`,
context manager). `gi`/`Gst` imported lazily inside these modules.

- **`GstFileSource(path)`** —
  `filesrc ! parsebin ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx !
  videoconvert ! video/x-raw,format=BGR ! appsink`. Delivers BGR numpy frames
  (what `TorchBackend.to_float` expects); `fps`/`size` from negotiated caps.
- **`GstRtspSource(url, latency=200)`** —
  `rtspsrc location=... latency=... ! (rtph264depay|rtph265depay) !
  (h264parse|h265parse) ! nvv4l2decoder ! nvvidconv ! ... ! appsink`. Default
  H.264 depay/parse; H.265 variant documented.
- **`GstNvencFileSink(path, fps, size, codec="h265", bitrate=12_000_000)`** —
  `appsrc ! videoconvert ! nvvidconv ! (nvv4l2h265enc|nvv4l2h264enc) !
  (h265parse|h264parse) ! (qtmux|matroskamux) ! filesink`. `write(bgr_frame)`
  pushes a buffer with PTS derived from `fps`; `release()` sends EOS and waits
  for the bus to confirm teardown.

**Testability:** pure helpers `build_decode_pipeline(...)` and
`build_encode_pipeline(...)` return the launch string; these are unit-tested on
x86 (no device needed). The classes wrap those strings plus the `gi` runtime.

### 4. Entry point & CLI (`evm_jetson.py`)

Separate from `realtime_evm.py` (its `torch`/`gi` imports don't exist on x86;
forcing them into the CPU CLI would break it). Reuses `EVMConfig`,
`EVMProcessor`, and the frame loop; only backend + I/O selection differ.

```
evm_jetson.py INPUT OUTPUT [flags]
```
- `INPUT`: file path or `rtsp://|http://` URL (scheme-sniffed →
  `GstFileSource`/`GstRtspSource`). `OUTPUT`: `.mp4`/`.mkv` → `GstNvencFileSink`.
- EVM flags identical to the CPU CLI: `--low` (0.2), `--high` (1.0), `--alpha`
  (20), `--levels` (4), `--lambda-c` (16), `--fps` (0 = infer).
- Jetson flags: `--half` (fp16), `--luma` (luminance-only; already in
  `EVMConfig`), `--codec h264|h265` (default **h265**), `--bitrate` (default
  12 Mbps), `--device cuda|cpu` (default `cuda`; `cpu` for off-device dry-runs).
- Wires `get_backend("torch")(device, half)` → `EVMProcessor(..., backend)` over
  a `GstSource → processor → GstNvencFileSink` loop.
- Exit codes: 0 success; 1 source open; 2 config validation; 3 sink/IO;
  **4 = environment unavailable** (no CUDA / missing GStreamer elements).
- Medical disclaimer in argparse epilog and printed to stderr on success.

## Error handling

- **Environment guard** at startup: check `torch.cuda.is_available()` (unless
  `--device cpu`) and probe required GStreamer elements; if absent → exit 4 with
  a message naming what is missing. Fail fast, not deep in a pipeline.
- **Lazy imports** of `torch` and `gi`/`Gst` so `import evm`, the CPU CLI, and
  the x86 test suite are unaffected.
- **GStreamer**: bus error/EOS handling; a pipeline that fails to reach PLAYING
  raises `IOError` (→ exit 3); `release()` always sends EOS and tears down even
  on exception (context managers).

## Testing strategy

**Run on x86 (real tests):**
- *Torch backend parity (unit):* with **torch CPU** installed, run the torch
  backend (CPU, float32) through pyramid/filter/color properties — α=0
  reconstruction-identity exact; pyramid + YIQ round-trips; odd-dim
  size-preservation; IIR DC-rejection and in-band pass.
- *Cross-backend parity (unit):* numpy vs torch-CPU on the same input agree
  within a documented tolerance.
- *Pipeline-string builders (unit):* `build_decode_pipeline` /
  `build_encode_pipeline` emit the exact element chains for file/RTSP ×
  h264/h265 with correct caps and bitrate.
- *Backend selection + injection (unit + integration):* `get_backend` returns
  the right backend; `EVMProcessor(..., backend=torch_cpu)` amplifies the
  synthetic oscillating clip (existing integration test, re-run on the torch
  path) — proving the injected backend end-to-end.
- *Regression:* the existing 29 tests still pass (numpy defaults unchanged).

**Device-gated (skipped on x86 via `skipif` for no-CUDA / missing elements):**
- Real NVDEC→EVM→NVENC file round-trip; fp16 path; on-device smoke test on
  `baby.mp4`.

**Manual on-device verification checklist (in README):**
- Install steps (NVIDIA torch wheel, `python3-gi`, plugin check).
- `evm_jetson.py baby.mp4 out.mp4 --codec h265` → output plays, motion
  magnified.
- RTSP input from a real camera → NVENC file out.
- Measure throughput (fps) and watch `tegrastats`/`nvidia-smi`; compare
  `--half` vs fp32 and `--luma` for bandwidth headroom.

The honest boundary: CPU-torch parity + string builders verify the **port's
correctness**; the **hardware path** (NVDEC/NVENC, the bridge, fp16 on GPU) is
verifiable only on-device, and that is stated explicitly.

## Dependencies

- **x86 dev/test** (`requirements-dev.txt`): existing deps + **torch CPU** (for
  parity tests). No GStreamer needed (string builders are pure; gst tests are
  skipped).
- **Jetson runtime** (`requirements-jetson.txt` + README): the **NVIDIA
  torch-for-Jetson wheel** (JetPack 6.x / CUDA 12.x) and **`python3-gi`** +
  GStreamer L4T plugins (`nvv4l2*`), installed from the BSP per the README — not
  pip-installable from PyPI.

## File structure

- `evm/backend.py` — numpy backend, **expanded** with `bgr_to_yiq`,
  `yiq_to_bgr`, `copy` (logic moved from `color.py`).
- `evm/backend_torch.py` — **new** torch/CUDA backend.
- `evm/backends.py` — **new** `get_backend(name)` selector.
- `evm/color.py` — becomes a thin shim that re-exports `bgr_to_yiq`/`yiq_to_bgr`
  from the numpy backend, so existing imports (`from evm import color`) and the
  `test_color.py` suite keep working unchanged.
- `evm/pyramid.py`, `evm/filters.py`, `evm/pipeline.py` — **modified** to accept
  an injected `backend` (numpy default).
- `evm/io/gst_sources.py`, `evm/io/gst_sinks.py` — **new** GStreamer I/O +
  pure pipeline-string builders.
- `evm_jetson.py` — **new** CLI entry point.
- `tests/` — new: `test_backend_torch.py`, `test_backend_parity.py`,
  `test_gst_pipeline_strings.py`, torch-path integration; device-gated tests
  with `skipif`.
- `requirements-dev.txt`, `requirements-jetson.txt`; README Jetson section.

## Future components (seams provided, not built here)

1. **NVENC RTSP-out server** — a `Sink` that publishes the magnified NVENC
   stream as a pullable RTSP feed (replaces `GstNvencFileSink` behind the same
   protocol).
2. **Zero-copy DMABUF/NVMM path** — keep frames in GPU memory end-to-end
   (NvBufSurface ↔ torch CUDA tensor), removing the CPU hop once measured.
3. **ONVIF wrapping** — to ingest the magnified stream into UniFi Protect.
