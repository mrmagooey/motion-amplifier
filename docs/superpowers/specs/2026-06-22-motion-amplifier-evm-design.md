# Motion Amplifier — Eulerian Video Magnification (EVM) Design

**Date:** 2026-06-22
**Status:** Approved for implementation

## Purpose

Real-time-capable Eulerian Video Magnification that amplifies subtle motion in
video — the motivating use case being visualizing a baby breathing. This is a
**visualization tool, not a medical breathing monitor**; that line is
deliberate and must be reflected in the README and CLI help.

This spec covers the **CPU reference implementation** plus the package
structure that lets two future components — a PyTorch/CUDA Jetson port and a
self-hosted NVENC RTSP-out server — plug in later without rewriting the
algorithm. Only the CPU/numpy path is built now; it runs and is fully testable
on an x86 Linux machine.

## Background / Throughline

EVM is a **bandwidth-bound float signal-processing pipeline, not a neural
network**. That single fact dictates the filter design (streamable IIR, not
batch FFT), the platform ranking, the optimization knobs (fp16, luma-only),
and why an int8 TPU is the wrong accelerator (quantization destroys the
sub-step signal EVM exists to amplify). The real-time requirement — accept a
stream, emit at the same resolution/fps with no look-ahead — drives the two
core design choices: a **recursive IIR temporal filter** and a
**size-preserving Laplacian pyramid**.

## Scope

**In scope (this implementation):**
- Shared, tested `evm` package with a numpy array-ops backend.
- Full CPU reference CLI: `realtime_evm.py INPUT OUTPUT [flags]`.
- Input sources: local **video file** and **RTSP/HTTP URL**.
- Output sink: **video file**.
- CLI flags for all EVM parameters, defaulting to a baby-breathing preset.

**Out of scope (later components, seams provided):**
- PyTorch/CUDA Jetson backend (`evm_torch_jetson.py`) — adds a torch
  implementation of `backend.py` primitives + GStreamer NVDEC/NVENC source/sink.
- NVENC RTSP-out server (`rtsp_out.py`) — adds one new `Sink`.
- Live webcam capture + on-screen window output.
- ffmpeg-piped network streaming out.
- ONVIF virtual-camera wrapping for ingest back into UniFi Protect.

## Architecture

### Module layout

```
motion-amplifier/
  evm/
    __init__.py
    backend.py      # array-ops seam: reduce/expand-to-size/blur/elementwise — numpy now
    pyramid.py      # size-preserving Laplacian pyramid (build + reconstruct)
    filters.py      # stateful one-pole IIR low-pass pair -> temporal band-pass
    color.py        # BGR<->YIQ conversion (amplify in YIQ)
    pipeline.py     # EVMProcessor: frame in -> magnified frame out, holds rolling state
    config.py       # EVMConfig dataclass + breathing preset defaults + validation
    io/
      __init__.py
      sources.py    # Source protocol; FileSource, RtspSource (cv2.VideoCapture)
      sinks.py      # Sink protocol; FileSink (cv2.VideoWriter)
  realtime_evm.py   # thin CLI entry: parse flags -> wire Source -> EVMProcessor -> Sink
  tests/
  requirements.txt
  README.md
```

### The backend seam (the "structure for all 3" payoff)

`backend.py` exposes every numeric primitive the algorithm needs as plain
functions over arrays: downsample/`reduce`, `expand` (upsample to an explicit
target size), Gaussian blur, and elementwise arithmetic. `pyramid.py`,
`filters.py`, and `pipeline.py` call **only** these primitives — never numpy
directly for the heavy ops. Consequently:

- **Jetson port** = a torch-tensor implementation of the same primitives plus
  GStreamer `Source`/`Sink`. No algorithm rewrite.
- **RTSP-out** = one additional `Sink` implementation.

Only the numpy backend is implemented in this iteration.

## Algorithm core

### Color space
Each BGR frame is converted to **YIQ** float32 in roughly [0,1] range. Linear
EVM amplifies all three YIQ channels (motion appears mostly in Y; chroma
amplification aids visibility). `--luma` zeroes the I/Q amplification.
Reconstruct YIQ -> BGR, clip to valid range, convert back to uint8.

### Size-preserving Laplacian pyramid
Build N levels. Each `reduce` records the **exact source size**; `expand`
upsamples back to that recorded size (not a blind x2), so odd dimensions
reconstruct identically. A Laplacian level is
`current - expand(reduce(current))`; the coarsest level is the residual
Gaussian. Reconstruction sums expansions back up. **Invariant:** with α=0 the
build→reconstruct round-trip is the identity (within float tolerance).

### Temporal band-pass = difference of two one-pole IIR low-passes
Per pyramid level, maintain two running low-pass states `lo1`, `lo2`:

```
lo1 += (1 - r1) * (level - lo1)      # slower cutoff (low_hz)
lo2 += (1 - r2) * (level - lo2)      # faster cutoff (high_hz)
bandpassed = lo2 - lo1
```

with `r1 = exp(-2π·low_hz/fps)` and `r2 = exp(-2π·high_hz/fps)`. Streamable:
pure rolling state, no look-ahead, no FFT.

**State init:** on the first frame, both low-pass states initialize to that
frame's pyramid, so `bandpassed` starts at zero (no startup transient spike).

### Amplify & reconstruct
```
magnified_level = level + alpha * spatial_mask(level) * bandpassed
```
`spatial_mask` attenuates levels whose spatial wavelength is finer than
`lambda_c`, preventing amplification of high-spatial-frequency noise.
Reconstruct the magnified pyramid back to a frame. The first ~`fps` frames are
IIR settling time and are simply allowed to warm up (no special-casing beyond
the zero-init above).

## Configuration & CLI

`EVMConfig` dataclass, defaults = baby-breathing preset:

| Param      | Flag         | Default | Meaning                                   |
|------------|--------------|---------|-------------------------------------------|
| `low_hz`   | `--low`      | 0.2     | band-pass lower edge (Hz)                 |
| `high_hz`  | `--high`     | 1.0     | band-pass upper edge (Hz; ~12–60 bpm)     |
| `alpha`    | `--alpha`    | 20.0    | amplification factor                      |
| `levels`   | `--levels`   | 4       | pyramid depth                             |
| `lambda_c` | `--lambda-c` | 16.0    | spatial-wavelength cutoff (px)            |
| `fps`      | `--fps`      | 0       | 0 = infer from source; else override      |
| `luma_only`| `--luma`     | False   | amplify Y channel only                    |

**CLI:** `realtime_evm.py INPUT OUTPUT [flags]`. INPUT is a file path or an
`rtsp://`/`http://` URL (scheme-sniffed to choose `FileSource` vs
`RtspSource`). OUTPUT is a file path. Frame size and (unless overridden) fps
come from the source; `FileSink` matches them.

### I/O protocols
- **Source:** `read() -> frame | None`, properties `fps`, `size`, `release()`;
  usable as a context manager. `FileSource` and `RtspSource` both wrap
  `cv2.VideoCapture`; RtspSource handles a reported fps of 0 by falling back to
  `--fps` or a sane default.
- **Sink:** `write(frame)`, `release()`; context manager. `FileSink` wraps
  `cv2.VideoWriter`.

## Error handling
- Unreadable source / unwritable sink → clear message, non-zero exit.
- `levels` too deep for the frame size → clamp to the max feasible depth and
  warn.
- `high_hz <= low_hz`, or `high_hz >= fps/2` (Nyquist) → validation error
  before any processing begins.
- Frames/handles are released via context managers even on exception.

## Testing strategy (three levels)

- **Unit:**
  - Pyramid build→reconstruct is identity at α=0 (float tolerance).
  - IIR band-pass on a synthetic 1-D signal: passes an in-band sinusoid,
    rejects DC and an out-of-band sinusoid (assert amplitude ratios).
  - BGR↔YIQ round-trip within tolerance.
  - `spatial_mask` shape/attenuation behavior.
- **Integration:**
  - Generate an in-memory synthetic clip: a low-contrast patch oscillating at a
    known in-band frequency over a static background. Run the full
    `EVMProcessor` frame-by-frame; assert the oscillation amplitude is
    measurably larger at output than input, and a static region is essentially
    unchanged.
  - `FileSource` → `FileSink` write/read round-trip via a temp file.
  - RTSP input exercised through a **fake `VideoCapture`** (no live server).
- **E2E:**
  - Invoke `realtime_evm.py` as a subprocess on a generated test video file;
    assert exit code 0 and a playable output of matching dimensions and
    frame count.
  - **Explicit note:** live RTSP is not exercised in the automated suite; it is
    faked at the integration level. Manual verification against a real
    RTSP/UniFi source is a documented manual step.

## Dependencies
- Python 3.12, project `venv`.
- `numpy`, `opencv-python` (its bundled ffmpeg handles RTSP input and file
  output — no system ffmpeg required).
- `pytest` for tests.
- `requirements.txt` pins these.

## Future components (seams only, not built here)
1. **Jetson/CUDA port** — torch backend + GStreamer NVDEC/NVENC source/sink;
   fp16 (`--half`) and luma-only as bandwidth levers.
2. **NVENC RTSP-out server** — GStreamer RTSP-server `Sink` with
   `.write()/.release()`.
3. **ONVIF wrapping** — to ingest the magnified stream back into UniFi Protect
   (Protect adopts third-party feeds via ONVIF, not raw RTSP).
