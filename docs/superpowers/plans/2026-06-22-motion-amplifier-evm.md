# Motion Amplifier (EVM) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CPU reference Eulerian Video Magnification tool that reads a video file or RTSP/HTTP URL, amplifies subtle motion via a size-preserving Laplacian pyramid + streamable IIR temporal band-pass, and writes a magnified video file.

**Architecture:** A small `evm` package whose numeric primitives live behind a thin `backend` seam (numpy now; torch later). `pyramid`, `filters`, `color`, and `pipeline` call only backend primitives. I/O is abstracted behind `Source`/`Sink` protocols. A thin `realtime_evm.py` CLI wires Source → EVMProcessor → Sink. Only the numpy/CPU path is built here.

**Tech Stack:** Python 3.12, numpy, opencv-python (bundled ffmpeg handles RTSP input + file output), pytest.

## Global Constraints

- Python 3.12; all work inside the project `.venv`.
- Dependencies limited to: `numpy`, `opencv-python`, `pytest`. Pinned in `requirements.txt`.
- This is a **visualization tool, not a medical breathing monitor** — this disclaimer must appear in README and CLI `--help` epilog.
- Algorithm processes in **YIQ** float32 space; amplify in YIQ, clip, return uint8 BGR.
- Temporal filter must be **streamable** (rolling IIR state, no look-ahead, no FFT).
- Pyramid must be **size-preserving** (odd dimensions reconstruct identically).
- Breathing preset defaults: `low_hz=0.2`, `high_hz=1.0`, `alpha=20.0`, `levels=4`, `lambda_c=16.0`, `fps=0` (infer), `luma_only=False`.
- TDD throughout: failing test first, minimal impl, passing test, commit. Frequent commits.
- All algorithm modules import numeric ops from `evm.backend` only — never call `cv2`/`numpy` heavy ops directly (this is the swap seam for the future torch backend). Plain numpy for shapes/arithmetic glue is fine; the resize/blur primitives must go through `backend`.

---

## File Structure

- `evm/__init__.py` — package marker, version.
- `evm/backend.py` — numpy array primitives: `to_float`, `to_uint8`, `reduce`, `expand`, `zeros_like`.
- `evm/color.py` — `bgr_to_yiq`, `yiq_to_bgr`.
- `evm/pyramid.py` — `build_laplacian`, `reconstruct`.
- `evm/filters.py` — `IIRBandpass` (stateful temporal band-pass over a pyramid).
- `evm/config.py` — `EVMConfig` dataclass + validation + `level_gains`.
- `evm/pipeline.py` — `EVMProcessor`.
- `evm/io/__init__.py`, `evm/io/sources.py`, `evm/io/sinks.py` — I/O protocols + impls.
- `realtime_evm.py` — CLI entry.
- `tests/…` — mirrors package.
- `requirements.txt`, `README.md`.

---

### Task 1: Project scaffold + numpy backend

**Files:**
- Create: `requirements.txt`, `evm/__init__.py`, `evm/backend.py`
- Test: `tests/test_backend.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `reduce(img: np.ndarray) -> np.ndarray` — Gaussian-blur then downsample to `((H+1)//2, (W+1)//2)`. Works on `HxW` or `HxWxC` float32.
  - `expand(img: np.ndarray, size: tuple[int,int]) -> np.ndarray` — upsample to exact `size=(H,W)` then Gaussian-blur. float32.
  - `to_float(img_uint8: np.ndarray) -> np.ndarray` — uint8 → float32 in [0,1].
  - `to_uint8(img_float: np.ndarray) -> np.ndarray` — float32 → clipped uint8 [0,255].
  - `zeros_like(img) -> np.ndarray`.

- [ ] **Step 1: Create the venv and install deps**

```bash
cd /home/peter/projects/motion-amplifier
python3 -m venv .venv
.venv/bin/python -m ensurepip --upgrade
.venv/bin/python -m pip install --quiet numpy opencv-python-headless pytest
printf 'numpy\nopencv-python-headless\npytest\n' > requirements.txt
```

Note: use `opencv-python-headless` (no GUI libs needed — output is a file, not a window). All `cv2` calls used here exist in headless.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_backend.py
import numpy as np
from evm import backend


def test_reduce_halves_dimensions():
    img = np.random.rand(11, 13, 3).astype(np.float32)
    out = backend.reduce(img)
    assert out.shape == (6, 7, 3)  # (11+1)//2, (13+1)//2


def test_expand_matches_requested_size():
    img = np.random.rand(6, 7, 3).astype(np.float32)
    out = backend.expand(img, (11, 13))
    assert out.shape == (11, 13, 3)


def test_to_float_to_uint8_roundtrip():
    u = np.array([[0, 128, 255]], dtype=np.uint8)
    f = backend.to_float(u)
    assert f.dtype == np.float32 and 0.0 <= f.min() and f.max() <= 1.0
    back = backend.to_uint8(f)
    assert np.array_equal(back, u)


def test_to_uint8_clips_out_of_range():
    f = np.array([[-0.5, 0.5, 1.5]], dtype=np.float32)
    out = backend.to_uint8(f)
    assert out.min() == 0 and out.max() == 255
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_backend.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm'`.

- [ ] **Step 4: Write minimal implementation**

```python
# evm/__init__.py
__version__ = "0.1.0"
```

```python
# evm/backend.py
"""Numpy implementation of the array-ops seam.

Every numeric primitive the EVM algorithm needs lives here. The pyramid,
filter, and pipeline modules call only these functions, so a future torch
backend can re-implement this interface without touching the algorithm.
"""
import cv2
import numpy as np

_KSIZE = (5, 5)


def to_float(img_uint8: np.ndarray) -> np.ndarray:
    return img_uint8.astype(np.float32) / 255.0


def to_uint8(img_float: np.ndarray) -> np.ndarray:
    return np.clip(img_float * 255.0, 0, 255).astype(np.uint8)


def zeros_like(img: np.ndarray) -> np.ndarray:
    return np.zeros_like(img)


def reduce(img: np.ndarray) -> np.ndarray:
    """Gaussian blur, then downsample to ((H+1)//2, (W+1)//2)."""
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, _KSIZE, 0)
    dst = cv2.resize(blurred, ((w + 1) // 2, (h + 1) // 2),
                     interpolation=cv2.INTER_LINEAR)
    return dst.astype(np.float32)


def expand(img: np.ndarray, size: tuple) -> np.ndarray:
    """Upsample to exact size=(H, W), then Gaussian blur."""
    h, w = size
    up = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.GaussianBlur(up, _KSIZE, 0)
    return out.astype(np.float32)
```

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_backend.py -v`
Expected: PASS (4 passed).

- [ ] **Step 6: Commit**

```bash
git add requirements.txt evm/__init__.py evm/backend.py tests/test_backend.py
git commit -m "feat: numpy backend seam (reduce/expand/dtype conversions)"
```

---

### Task 2: Size-preserving Laplacian pyramid

**Files:**
- Create: `evm/pyramid.py`
- Test: `tests/test_pyramid.py`

**Interfaces:**
- Consumes: `evm.backend.reduce`, `evm.backend.expand`.
- Produces:
  - `build_laplacian(img: np.ndarray, levels: int) -> list[np.ndarray]` — returns `levels + 1` arrays: indices `0..levels-1` are Laplacian detail levels (finest first), index `levels` is the residual Gaussian (coarsest).
  - `reconstruct(pyr: list[np.ndarray]) -> np.ndarray` — inverse; returns an array equal to the input of `build_laplacian` within float tolerance.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pyramid.py
import numpy as np
from evm import pyramid


def test_build_returns_levels_plus_one():
    img = np.random.rand(64, 48, 3).astype(np.float32)
    pyr = pyramid.build_laplacian(img, levels=4)
    assert len(pyr) == 5
    assert pyr[0].shape == (64, 48, 3)  # finest matches input


def test_reconstruct_is_identity():
    img = np.random.rand(64, 48, 3).astype(np.float32)
    pyr = pyramid.build_laplacian(img, levels=4)
    out = pyramid.reconstruct(pyr)
    assert out.shape == img.shape
    assert np.allclose(out, img, atol=1e-4)


def test_reconstruct_identity_odd_dimensions():
    img = np.random.rand(57, 31, 3).astype(np.float32)
    pyr = pyramid.build_laplacian(img, levels=3)
    out = pyramid.reconstruct(pyr)
    assert out.shape == img.shape
    assert np.allclose(out, img, atol=1e-4)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_pyramid.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.pyramid'`.

- [ ] **Step 3: Write minimal implementation**

```python
# evm/pyramid.py
"""Size-preserving Laplacian pyramid.

Each level records the exact size of the level above it, so expand() restores
the precise dimensions even for odd sizes. The Laplacian/reconstruct pair is a
telescoping sum, so reconstruct() is an exact (float-tolerance) inverse of
build_laplacian() regardless of the blur kernel.
"""
import numpy as np

from . import backend


def build_laplacian(img: np.ndarray, levels: int) -> list:
    gaussian = [img]
    for _ in range(levels):
        gaussian.append(backend.reduce(gaussian[-1]))

    laplacian = []
    for i in range(levels):
        target = gaussian[i].shape[:2]
        expanded = backend.expand(gaussian[i + 1], target)
        laplacian.append(gaussian[i] - expanded)
    laplacian.append(gaussian[-1])  # residual Gaussian (coarsest)
    return laplacian


def reconstruct(pyr: list) -> np.ndarray:
    img = pyr[-1]
    for i in range(len(pyr) - 2, -1, -1):
        img = backend.expand(img, pyr[i].shape[:2]) + pyr[i]
    return img
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_pyramid.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add evm/pyramid.py tests/test_pyramid.py
git commit -m "feat: size-preserving Laplacian pyramid with exact reconstruction"
```

---

### Task 3: BGR↔YIQ color conversion

**Files:**
- Create: `evm/color.py`
- Test: `tests/test_color.py`

**Interfaces:**
- Consumes: nothing (pure numpy matrix math — allowed; this is glue, not a resize/blur primitive).
- Produces:
  - `bgr_to_yiq(bgr: np.ndarray) -> np.ndarray` — input float32 BGR in [0,1] (`HxWx3`), returns float32 YIQ.
  - `yiq_to_bgr(yiq: np.ndarray) -> np.ndarray` — inverse, returns float32 BGR.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_color.py
import numpy as np
from evm import color


def test_yiq_roundtrip():
    bgr = np.random.rand(8, 8, 3).astype(np.float32)
    yiq = color.bgr_to_yiq(bgr)
    back = color.yiq_to_bgr(yiq)
    assert back.shape == bgr.shape
    assert np.allclose(back, bgr, atol=1e-5)


def test_grayscale_has_zero_chroma():
    gray = np.full((4, 4, 3), 0.5, dtype=np.float32)  # equal B=G=R
    yiq = color.bgr_to_yiq(gray)
    assert np.allclose(yiq[..., 1], 0.0, atol=1e-5)  # I
    assert np.allclose(yiq[..., 2], 0.0, atol=1e-5)  # Q
    assert np.allclose(yiq[..., 0], 0.5, atol=1e-5)  # Y
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_color.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.color'`.

- [ ] **Step 3: Write minimal implementation**

```python
# evm/color.py
"""BGR<->YIQ conversion. OpenCV frames are BGR; EVM amplifies in YIQ."""
import numpy as np

# RGB -> YIQ
_RGB2YIQ = np.array([
    [0.299, 0.587, 0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523, 0.312],
], dtype=np.float32)
_YIQ2RGB = np.linalg.inv(_RGB2YIQ).astype(np.float32)


def bgr_to_yiq(bgr: np.ndarray) -> np.ndarray:
    rgb = bgr[..., ::-1]
    return rgb @ _RGB2YIQ.T


def yiq_to_bgr(yiq: np.ndarray) -> np.ndarray:
    rgb = yiq @ _YIQ2RGB.T
    return np.ascontiguousarray(rgb[..., ::-1])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_color.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add evm/color.py tests/test_color.py
git commit -m "feat: BGR<->YIQ color conversion"
```

---

### Task 4: Streamable IIR temporal band-pass

**Files:**
- Create: `evm/filters.py`
- Test: `tests/test_filters.py`

**Interfaces:**
- Consumes: `evm.backend.zeros_like`.
- Produces:
  - `class IIRBandpass(low_hz: float, high_hz: float, fps: float)` with method
    `process(pyr: list[np.ndarray]) -> list[np.ndarray]`. Maintains two per-level
    one-pole low-pass states; returns the band-passed pyramid (`lo2 - lo1`). On the
    first call it initializes both states to the incoming pyramid and returns
    all-zero arrays (no startup transient).
  - `r1 = exp(-2π·low_hz/fps)` (slower), `r2 = exp(-2π·high_hz/fps)` (faster).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_filters.py
import numpy as np
from evm.filters import IIRBandpass


def _run(signal, low, high, fps):
    """Drive a scalar signal (as 1x1x1 'pyramids') and return band-pass output."""
    flt = IIRBandpass(low, high, fps)
    out = []
    for s in signal:
        pyr = [np.array([[[s]]], dtype=np.float32)]
        out.append(float(flt.process(pyr)[0][0, 0, 0]))
    return np.array(out)


def test_first_call_returns_zero():
    flt = IIRBandpass(0.2, 1.0, 30.0)
    pyr = [np.full((2, 2, 3), 5.0, dtype=np.float32)]
    out = flt.process(pyr)
    assert np.allclose(out[0], 0.0)


def test_dc_is_rejected():
    out = _run(np.full(300, 7.0), 0.2, 1.0, 30.0)
    assert abs(out[-1]) < 1e-3  # constant input -> ~zero output after settling


def test_in_band_passes_more_than_out_of_band():
    fps, n = 30.0, 600
    t = np.arange(n) / fps
    in_band = np.sin(2 * np.pi * 0.5 * t)    # 0.5 Hz, inside [0.2, 1.0]
    out_band = np.sin(2 * np.pi * 8.0 * t)   # 8 Hz, far above band
    a_in = np.abs(_run(in_band, 0.2, 1.0, fps)[fps_settle:]).max()
    a_out = np.abs(_run(out_band, 0.2, 1.0, fps)[fps_settle:]).max()
    assert a_in > 3 * a_out


fps_settle = 120  # discard settling samples
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_filters.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.filters'`.

- [ ] **Step 3: Write minimal implementation**

```python
# evm/filters.py
"""Streamable temporal band-pass as the difference of two one-pole IIR
low-pass filters, applied per pyramid level against rolling state."""
import math

from . import backend


class IIRBandpass:
    def __init__(self, low_hz: float, high_hz: float, fps: float):
        self.r1 = math.exp(-2.0 * math.pi * low_hz / fps)   # slower cutoff
        self.r2 = math.exp(-2.0 * math.pi * high_hz / fps)  # faster cutoff
        self._lo1 = None
        self._lo2 = None

    def process(self, pyr: list) -> list:
        if self._lo1 is None:
            self._lo1 = [level.copy() for level in pyr]
            self._lo2 = [level.copy() for level in pyr]
            return [backend.zeros_like(level) for level in pyr]

        out = []
        for i, level in enumerate(pyr):
            self._lo1[i] += (1.0 - self.r1) * (level - self._lo1[i])
            self._lo2[i] += (1.0 - self.r2) * (level - self._lo2[i])
            out.append(self._lo2[i] - self._lo1[i])
        return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_filters.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add evm/filters.py tests/test_filters.py
git commit -m "feat: streamable IIR temporal band-pass filter"
```

---

### Task 5: Config, validation, and spatial level gains

**Files:**
- Create: `evm/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `@dataclass EVMConfig` with fields `low_hz=0.2, high_hz=1.0, alpha=20.0, levels=4, lambda_c=16.0, fps=0.0, luma_only=False`.
  - `EVMConfig.validate(self, effective_fps: float) -> None` — raises `ValueError` if `high_hz <= low_hz` or `high_hz >= effective_fps/2` (Nyquist) or `alpha < 0` or `levels < 1`.
  - `level_gains(level_shapes: list[tuple[int,int]], alpha: float, lambda_c: float) -> list[float]` — per-level amplification gain (already scaled by alpha) using the Wu et al. linear attenuation; finest (index 0) and coarsest (last) levels get gain 0.0; interior levels are clamped to `[0, alpha]`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
import pytest
from evm.config import EVMConfig, level_gains


def test_defaults_are_breathing_preset():
    c = EVMConfig()
    assert (c.low_hz, c.high_hz, c.alpha, c.levels, c.lambda_c) == (0.2, 1.0, 20.0, 4, 16.0)
    assert c.fps == 0.0 and c.luma_only is False


def test_validate_rejects_inverted_band():
    with pytest.raises(ValueError):
        EVMConfig(low_hz=1.0, high_hz=0.5).validate(30.0)


def test_validate_rejects_above_nyquist():
    with pytest.raises(ValueError):
        EVMConfig(low_hz=0.2, high_hz=20.0).validate(30.0)  # nyquist=15


def test_validate_accepts_breathing_at_30fps():
    EVMConfig().validate(30.0)  # no raise


def test_level_gains_zero_at_extremes_and_bounded():
    shapes = [(480, 640), (240, 320), (120, 160), (60, 80), (30, 40)]
    gains = level_gains(shapes, alpha=20.0, lambda_c=16.0)
    assert len(gains) == 5
    assert gains[0] == 0.0 and gains[-1] == 0.0
    assert all(0.0 <= g <= 20.0 for g in gains)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.config'`.

- [ ] **Step 3: Write minimal implementation**

```python
# evm/config.py
"""EVM parameters, validation, and spatial (per-level) amplification gains."""
import math
from dataclasses import dataclass


@dataclass
class EVMConfig:
    low_hz: float = 0.2
    high_hz: float = 1.0
    alpha: float = 20.0
    levels: int = 4
    lambda_c: float = 16.0
    fps: float = 0.0          # 0 => infer from source
    luma_only: bool = False

    def validate(self, effective_fps: float) -> None:
        if self.levels < 1:
            raise ValueError("levels must be >= 1")
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0")
        if self.high_hz <= self.low_hz:
            raise ValueError("high_hz must be greater than low_hz")
        if self.high_hz >= effective_fps / 2.0:
            raise ValueError(
                f"high_hz ({self.high_hz}) must be below Nyquist "
                f"({effective_fps / 2.0}) for fps={effective_fps}")


def level_gains(level_shapes: list, alpha: float, lambda_c: float) -> list:
    """Wu et al. linear spatial attenuation. level_shapes[0] is the finest
    (full-resolution) level; the last entry is the coarsest residual."""
    n = len(level_shapes)
    h0, w0 = level_shapes[0]
    delta = lambda_c / 8.0 / (1.0 + alpha)
    lam = math.sqrt(h0 * h0 + w0 * w0)
    gains = [0.0] * n
    # Iterate coarsest -> finest; spatial wavelength halves toward finer levels.
    for level in range(n - 1, -1, -1):
        curr = lam / delta / 8.0 - 1.0
        if level == 0 or level == n - 1:
            gains[level] = 0.0
        else:
            gains[level] = float(min(alpha, max(0.0, curr)))
        lam /= 2.0
    return gains
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_config.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```bash
git add evm/config.py tests/test_config.py
git commit -m "feat: EVMConfig, validation, and Wu linear level gains"
```

---

### Task 6: EVMProcessor pipeline

**Files:**
- Create: `evm/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `evm.backend` (`to_float`, `to_uint8`), `evm.color`, `evm.pyramid`, `evm.filters.IIRBandpass`, `evm.config` (`EVMConfig`, `level_gains`).
- Produces:
  - `class EVMProcessor(config: EVMConfig, fps: float, frame_size: tuple[int,int])` where `frame_size=(H,W)`. Constructor clamps `config.levels` to the max feasible for the frame size (warns via `warnings.warn` if clamped), validates the config against `fps`, and precomputes per-level gains lazily on first frame (when level shapes are known).
  - `process(frame_bgr: np.ndarray) -> np.ndarray` — takes a uint8 BGR frame, returns a uint8 BGR magnified frame of identical shape. Pure rolling state; safe to call frame-by-frame.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_pipeline.py
import numpy as np
from evm.config import EVMConfig
from evm.pipeline import EVMProcessor


def _oscillating_clip(n, fps, freq, h=64, w=64):
    """Static gray background with a low-contrast patch whose brightness
    oscillates at `freq` Hz. Returns list of uint8 BGR frames."""
    frames = []
    for i in range(n):
        f = np.full((h, w, 3), 128, dtype=np.float32)
        delta = 4.0 * np.sin(2 * np.pi * freq * i / fps)  # +/-4 levels, subtle
        f[20:40, 20:40, :] += delta
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


def test_output_shape_and_dtype_preserved():
    proc = EVMProcessor(EVMConfig(), fps=30.0, frame_size=(64, 64))
    out = proc.process(np.full((64, 64, 3), 100, dtype=np.uint8))
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8


def test_in_band_motion_is_amplified():
    fps, n, freq = 30.0, 300, 0.5
    frames = _oscillating_clip(n, fps, freq)
    proc = EVMProcessor(EVMConfig(alpha=30.0), fps=fps, frame_size=(64, 64))
    outs = [proc.process(f) for f in frames]
    settle = 150
    patch_in = np.array([float(f[20:40, 20:40, 1].mean()) for f in frames[settle:]])
    patch_out = np.array([float(o[20:40, 20:40, 1].mean()) for o in outs[settle:]])
    # amplified output should swing wider than the input patch
    assert patch_out.std() > 1.5 * patch_in.std()


def test_static_region_far_less_affected_than_patch():
    fps, n, freq = 30.0, 200, 0.5
    frames = _oscillating_clip(n, fps, freq)
    proc = EVMProcessor(EVMConfig(alpha=30.0), fps=fps, frame_size=(64, 64))
    outs = [proc.process(f) for f in frames]
    settle = 150
    # corner is far from the moving patch; blur may leak a little, so compare
    # relatively: the static corner must vary far less than the moving patch.
    corner = np.array([float(o[0:8, 0:8, 1].mean()) for o in outs[settle:]])
    patch = np.array([float(o[20:40, 20:40, 1].mean()) for o in outs[settle:]])
    assert corner.std() * 5 < patch.std()


def test_levels_clamped_for_tiny_frame():
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        EVMProcessor(EVMConfig(levels=10), fps=30.0, frame_size=(16, 16))
        assert any("levels" in str(x.message).lower() for x in w)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_pipeline.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.pipeline'`.

- [ ] **Step 3: Write minimal implementation**

```python
# evm/pipeline.py
"""EVMProcessor: per-frame magnification holding rolling temporal state."""
import math
import warnings

import numpy as np

from . import backend, color, pyramid
from .config import EVMConfig, level_gains
from .filters import IIRBandpass


def _max_levels(frame_size: tuple) -> int:
    h, w = frame_size
    return max(1, int(math.floor(math.log2(max(1, min(h, w))))))


class EVMProcessor:
    def __init__(self, config: EVMConfig, fps: float, frame_size: tuple):
        self.fps = fps
        cap = _max_levels(frame_size)
        levels = config.levels
        if levels > cap:
            warnings.warn(
                f"levels={levels} too deep for frame {frame_size}; "
                f"clamping to {cap}")
            levels = cap
        self.levels = levels
        self.config = config
        config.validate(fps)
        self.filter = IIRBandpass(config.low_hz, config.high_hz, fps)
        self._gains = None  # computed on first frame from real level shapes

    def process(self, frame_bgr: np.ndarray) -> np.ndarray:
        yiq = color.bgr_to_yiq(backend.to_float(frame_bgr))
        pyr = pyramid.build_laplacian(yiq, self.levels)
        if self._gains is None:
            shapes = [lvl.shape[:2] for lvl in pyr]
            self._gains = level_gains(shapes, self.config.alpha,
                                      self.config.lambda_c)
        band = self.filter.process(pyr)
        magnified = []
        for i, lvl in enumerate(pyr):
            boost = self._gains[i] * band[i]
            if self.config.luma_only:
                boost = boost.copy()
                boost[..., 1] = 0.0  # I
                boost[..., 2] = 0.0  # Q
            magnified.append(lvl + boost)
        out_yiq = pyramid.reconstruct(magnified)
        return backend.to_uint8(color.yiq_to_bgr(out_yiq))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_pipeline.py -v`
Expected: PASS (4 passed).

- [ ] **Step 5: Commit**

```bash
git add evm/pipeline.py tests/test_pipeline.py
git commit -m "feat: EVMProcessor frame-by-frame magnification pipeline"
```

---

### Task 7: I/O sources and sinks

**Files:**
- Create: `evm/io/__init__.py`, `evm/io/sources.py`, `evm/io/sinks.py`
- Test: `tests/test_io.py`

**Interfaces:**
- Consumes: nothing from earlier evm modules (wraps `cv2`).
- Produces:
  - `evm/io/sources.py`:
    - `class FileSource(path: str)` and `class RtspSource(url: str, fps_fallback: float = 30.0)`.
      Both: properties `fps: float`, `size: tuple[int,int]` (H, W); methods `read() -> np.ndarray | None`, `release()`; usable as a context manager. `RtspSource` uses `fps_fallback` when the stream reports fps <= 0.
    - `open_source(uri: str, fps_fallback: float = 30.0) -> Source` — returns `RtspSource` if `uri` starts with `rtsp://`/`http://`/`https://`, else `FileSource`.
  - `evm/io/sinks.py`:
    - `class FileSink(path: str, fps: float, size: tuple[int,int])` — `size=(H,W)`; methods `write(frame)`, `release()`; context manager; uses `cv2.VideoWriter` with `mp4v` fourcc.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_io.py
import numpy as np
from evm.io.sources import FileSource, RtspSource, open_source
from evm.io.sinks import FileSink


def test_open_source_dispatch():
    assert isinstance(open_source("rtsp://host/stream"), RtspSource)
    assert isinstance(open_source("http://host/stream"), RtspSource)
    assert isinstance(open_source("/tmp/clip.mp4"), FileSource)


def test_file_sink_then_source_roundtrip(tmp_path):
    out = str(tmp_path / "clip.mp4")
    h, w, n = 48, 64, 20
    with FileSink(out, fps=30.0, size=(h, w)) as sink:
        for _ in range(n):
            sink.write(np.full((h, w, 3), 120, dtype=np.uint8))
    with FileSource(out) as src:
        assert src.size == (h, w)
        count = 0
        while src.read() is not None:
            count += 1
    assert count == n


def test_rtsp_source_fps_fallback(monkeypatch):
    """RtspSource falls back when the stream reports fps <= 0."""
    import evm.io.sources as s

    class FakeCap:
        def isOpened(self): return True
        def get(self, prop):
            import cv2
            if prop == cv2.CAP_PROP_FPS: return 0.0
            if prop == cv2.CAP_PROP_FRAME_WIDTH: return 320.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT: return 240.0
            return 0.0
        def read(self): return False, None
        def release(self): pass

    monkeypatch.setattr(s.cv2, "VideoCapture", lambda *a, **k: FakeCap())
    src = RtspSource("rtsp://x", fps_fallback=25.0)
    assert src.fps == 25.0
    assert src.size == (240, 320)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_io.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.io'`.

- [ ] **Step 3: Write minimal implementation**

```python
# evm/io/__init__.py
```

```python
# evm/io/sources.py
"""Video input sources behind a common protocol."""
import cv2


class _CaptureSource:
    def __init__(self, cap, fps_fallback=30.0):
        self._cap = cap
        if not cap.isOpened():
            raise IOError("could not open video source")
        reported = cap.get(cv2.CAP_PROP_FPS)
        self.fps = reported if reported and reported > 0 else fps_fallback
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.size = (h, w)

    def read(self):
        ok, frame = self._cap.read()
        return frame if ok else None

    def release(self):
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class FileSource(_CaptureSource):
    def __init__(self, path: str):
        super().__init__(cv2.VideoCapture(path))


class RtspSource(_CaptureSource):
    def __init__(self, url: str, fps_fallback: float = 30.0):
        super().__init__(cv2.VideoCapture(url), fps_fallback=fps_fallback)


def open_source(uri: str, fps_fallback: float = 30.0):
    if uri.startswith(("rtsp://", "http://", "https://")):
        return RtspSource(uri, fps_fallback=fps_fallback)
    return FileSource(uri)
```

```python
# evm/io/sinks.py
"""Video output sinks behind a common protocol."""
import cv2


class FileSink:
    def __init__(self, path: str, fps: float, size: tuple):
        h, w = size
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        if not self._writer.isOpened():
            raise IOError(f"could not open video writer for {path}")

    def write(self, frame):
        self._writer.write(frame)

    def release(self):
        self._writer.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_io.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add evm/io tests/test_io.py
git commit -m "feat: file/RTSP sources and file sink with shared protocols"
```

---

### Task 8: CLI entry point + end-to-end test + README

**Files:**
- Create: `realtime_evm.py`, `README.md`
- Test: `tests/test_e2e.py`

**Interfaces:**
- Consumes: `evm.config.EVMConfig`, `evm.pipeline.EVMProcessor`, `evm.io.sources.open_source`, `evm.io.sinks.FileSink`.
- Produces: a CLI `realtime_evm.py INPUT OUTPUT [flags]` returning exit code 0 on success, non-zero on error.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_e2e.py
import subprocess
import sys
import numpy as np
import cv2


def _make_clip(path, n=60, h=64, w=64, fps=30.0):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for i in range(n):
        f = np.full((h, w, 3), 128, dtype=np.uint8)
        f[20:40, 20:40, :] = 128 + int(4 * np.sin(2 * np.pi * 0.5 * i / fps))
        vw.write(f)
    vw.release()


def test_cli_processes_file(tmp_path):
    src = str(tmp_path / "in.mp4")
    dst = str(tmp_path / "out.mp4")
    _make_clip(src, n=60)
    result = subprocess.run(
        [sys.executable, "realtime_evm.py", src, dst, "--fps", "30"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    cap = cv2.VideoCapture(dst)
    count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    assert count == 60


def test_cli_errors_on_missing_input(tmp_path):
    result = subprocess.run(
        [sys.executable, "realtime_evm.py",
         str(tmp_path / "nope.mp4"), str(tmp_path / "out.mp4")],
        capture_output=True, text=True)
    assert result.returncode != 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_e2e.py -v`
Expected: FAIL — `realtime_evm.py` does not exist (non-zero exit / FileNotFound).

- [ ] **Step 3: Write minimal implementation**

```python
# realtime_evm.py
"""Eulerian Video Magnification — CPU reference CLI.

VISUALIZATION TOOL, NOT A MEDICAL DEVICE. Do not use as a breathing monitor.
"""
import argparse
import sys

from evm.config import EVMConfig
from evm.io.sinks import FileSink
from evm.io.sources import open_source
from evm.pipeline import EVMProcessor

_DISCLAIMER = ("This is a visualization tool, NOT a medical breathing monitor. "
               "Do not rely on it for clinical or safety purposes.")


def build_parser():
    p = argparse.ArgumentParser(
        description="Eulerian Video Magnification (CPU reference).",
        epilog=_DISCLAIMER)
    p.add_argument("input", help="video file path or rtsp://|http:// URL")
    p.add_argument("output", help="output video file path (.mp4)")
    p.add_argument("--low", type=float, default=0.2, dest="low_hz")
    p.add_argument("--high", type=float, default=1.0, dest="high_hz")
    p.add_argument("--alpha", type=float, default=20.0)
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--lambda-c", type=float, default=16.0, dest="lambda_c")
    p.add_argument("--fps", type=float, default=0.0,
                   help="0 = infer from source")
    p.add_argument("--luma", action="store_true", dest="luma_only",
                   help="amplify luminance only")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config = EVMConfig(
        low_hz=args.low_hz, high_hz=args.high_hz, alpha=args.alpha,
        levels=args.levels, lambda_c=args.lambda_c, fps=args.fps,
        luma_only=args.luma_only)
    try:
        source = open_source(args.input)
    except IOError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    effective_fps = config.fps if config.fps > 0 else source.fps
    try:
        config.validate(effective_fps)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        source.release()
        return 2

    processor = EVMProcessor(config, fps=effective_fps, frame_size=source.size)
    try:
        with source, FileSink(args.output, effective_fps, source.size) as sink:
            while True:
                frame = source.read()
                if frame is None:
                    break
                sink.write(processor.process(frame))
    except IOError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    print(_DISCLAIMER, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

Also create `README.md`:

```markdown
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_e2e.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/python -m pytest -v`
Expected: ALL PASS.

- [ ] **Step 6: Commit**

```bash
git add realtime_evm.py README.md tests/test_e2e.py
git commit -m "feat: realtime_evm CLI, end-to-end test, and README"
```

---

## Notes for the implementer

- Run every `pytest` command from the project root using `.venv/bin/python -m pytest` so the `evm` package is importable (no install step needed).
- If `cv2.VideoWriter` fails to open with `mp4v`, the opencv-python-headless wheel still bundles ffmpeg; confirm the output path's directory exists. Do not silently fall back to another codec — surface the IOError.
- Keep all heavy resize/blur ops inside `evm/backend.py`. If a later task needs a new primitive, add it to `backend.py` rather than calling `cv2` from the algorithm modules.
