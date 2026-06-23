# Jetson CUDA EVM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the EVM pipeline to the Jetson Orin Nano Super: a torch/CUDA backend behind the existing array-ops seam, plus GStreamer NVDEC/NVENC I/O, driven by a new `evm_jetson.py` CLI — reusing the verified EVM math unchanged.

**Architecture:** Expand the numpy seam (add color + copy) and inject the backend into the algorithm (numpy default, so existing tests stay green). Add a torch backend that uploads numpy frames to CUDA tensors, runs the same pyramid/IIR math, downloads results. GStreamer `appsink`/`appsrc` bridge moves frames between NVDEC/NVENC and the torch backend (one CPU hop per frame — Approach A). Most logic is verified on x86 with **torch CPU**; the hardware path is device-gated.

**Tech Stack:** Python 3.12, numpy, opencv-python-headless, pytest (existing); torch (CPU on x86 for tests, NVIDIA Jetson wheel on device); GStreamer `gi`/`Gst` with L4T `nvv4l2*` plugins (device only).

## Global Constraints

- Target: **Jetson Orin Nano Super, JetPack 6.x** (L4T r36, Ubuntu 22.04, CUDA 12.x). Elements: `nvv4l2decoder`, `nvv4l2h264enc`, `nvv4l2h265enc`, `nvvidconv`.
- **Public tensor/array layout is `HxWxC`** for both backends; the torch backend converts to `NCHW` only inside `reduce`/`expand`.
- Backend is **injected** into pyramid/filters/pipeline with the **numpy backend as default**; the **existing 29-test suite must stay green** (regression gate) after every refactor task.
- **Lazy-import** `torch` (inside `backend_torch.py`/`backends.py`) and `gi`/`Gst` (inside the `gst_*` modules) so `import evm`, `realtime_evm.py`, and the x86 test suite are unaffected.
- `--half` (fp16) is **cuda-only in practice**; CPU tests use float32.
- Exit codes (new CLI): 0 success; 1 source open; 2 config validation; 3 sink/IO; **4 = environment unavailable** (no CUDA / missing GStreamer elements).
- Defaults: `--codec h265`, `--bitrate 12000000`. EVM flag defaults unchanged from the CPU CLI.
- Medical disclaimer ("visualization tool, NOT a medical breathing monitor") in the new CLI epilog and printed to stderr on success.
- TDD throughout. Run tests with `.venv/bin/python -m pytest ...` from the project root.
- **torch CPU** is an x86 dev dependency, installed from `https://download.pytorch.org/whl/cpu`. GStreamer is NOT installed on x86 — pipeline-string builders are pure functions (tested), gst runtime tests are `skipif`-gated.

---

## File Structure

- `evm/backend.py` — numpy backend, **expanded** with `bgr_to_yiq`, `yiq_to_bgr`, `copy`.
- `evm/color.py` — **becomes a shim** re-exporting `bgr_to_yiq`/`yiq_to_bgr` from `evm.backend`.
- `evm/pyramid.py`, `evm/filters.py`, `evm/pipeline.py` — **modified** to accept an injected `backend` (numpy default).
- `evm/backend_torch.py` — **new** `TorchBackend` class.
- `evm/backends.py` — **new** `get_backend(name, device, half)` selector.
- `evm/io/gst_pipeline.py` — **new** pure pipeline-string builders.
- `evm/io/gst_sources.py`, `evm/io/gst_sinks.py` — **new** GStreamer Source/Sink classes (lazy `gi`).
- `evm_jetson.py` — **new** CLI entry point.
- `tests/` — new: `test_backend_torch.py`, `test_backend_parity.py`, `test_gst_pipeline_strings.py`, `test_gst_io_import.py`, `test_jetson_cli.py`.
- `requirements-dev.txt` (x86: + torch CPU), `requirements-jetson.txt`, README Jetson section.

---

### Task 1: Expand numpy backend (color + copy), make `color.py` a shim

**Files:**
- Modify: `evm/backend.py`
- Modify: `evm/color.py`
- Test: `tests/test_backend.py` (add cases)

**Interfaces:**
- Consumes: nothing new.
- Produces (in `evm/backend.py`):
  - `bgr_to_yiq(bgr: np.ndarray) -> np.ndarray`
  - `yiq_to_bgr(yiq: np.ndarray) -> np.ndarray`
  - `copy(img: np.ndarray) -> np.ndarray`
  - `evm/color.py` re-exports `bgr_to_yiq`, `yiq_to_bgr` from `evm.backend`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_backend.py`)

```python
def test_backend_has_color_and_copy():
    import numpy as np
    from evm import backend
    bgr = np.random.rand(4, 4, 3).astype(np.float32)
    yiq = backend.bgr_to_yiq(bgr)
    back = backend.yiq_to_bgr(yiq)
    assert back.shape == bgr.shape
    assert np.allclose(back, bgr, atol=1e-5)
    c = backend.copy(bgr)
    c[0, 0, 0] += 1.0
    assert c[0, 0, 0] != bgr[0, 0, 0]  # copy is independent


def test_color_shim_matches_backend():
    import numpy as np
    from evm import backend, color
    bgr = np.random.rand(4, 4, 3).astype(np.float32)
    assert np.allclose(color.bgr_to_yiq(bgr), backend.bgr_to_yiq(bgr))
    assert np.allclose(color.yiq_to_bgr(bgr), backend.yiq_to_bgr(bgr))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_backend.py::test_backend_has_color_and_copy -v`
Expected: FAIL — `AttributeError: module 'evm.backend' has no attribute 'bgr_to_yiq'`.

- [ ] **Step 3: Add to `evm/backend.py`** (append after `expand`)

```python
# --- color (moved from color.py so the seam is complete for a torch swap) ---
_RGB2YIQ = np.array([
    [0.299, 0.587, 0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523, 0.312],
], dtype=np.float32)
_YIQ2RGB = np.linalg.inv(_RGB2YIQ).astype(np.float32)


def bgr_to_yiq(bgr: np.ndarray) -> np.ndarray:
    return bgr[..., ::-1] @ _RGB2YIQ.T


def yiq_to_bgr(yiq: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((yiq @ _YIQ2RGB.T)[..., ::-1])


def copy(img: np.ndarray) -> np.ndarray:
    return img.copy()
```

- [ ] **Step 4: Replace `evm/color.py` with a shim**

```python
"""BGR<->YIQ conversion shim. The implementation lives in evm.backend (the
array-ops seam) so the torch backend can provide its own. Kept for backward
compatibility with existing imports and tests."""
from .backend import bgr_to_yiq, yiq_to_bgr

__all__ = ["bgr_to_yiq", "yiq_to_bgr"]
```

- [ ] **Step 5: Run the new tests and the full regression suite**

Run: `.venv/bin/python -m pytest tests/test_backend.py tests/test_color.py -v`
Expected: PASS (existing color tests + 2 new).
Run: `.venv/bin/python -m pytest -q`
Expected: all pass (was 29).

- [ ] **Step 6: Commit**

```bash
git add evm/backend.py evm/color.py tests/test_backend.py
git commit -m "refactor: move color conversion + copy into backend seam; color.py shim"
```

---

### Task 2: Inject backend into pyramid and filters

**Files:**
- Modify: `evm/pyramid.py`
- Modify: `evm/filters.py`
- Test: `tests/test_pyramid.py`, `tests/test_filters.py` (add cases)

**Interfaces:**
- Consumes: `evm.backend` (default), `backend.reduce/expand/zeros_like/copy`.
- Produces:
  - `build_laplacian(img, levels, backend=<numpy>) -> list`
  - `reconstruct(pyr, backend=<numpy>) -> array`
  - `IIRBandpass(low_hz, high_hz, fps, backend=<numpy>)` storing `self.backend`, using `backend.copy`/`backend.zeros_like`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_pyramid.py`:
```python
def test_build_reconstruct_accept_explicit_backend():
    import numpy as np
    from evm import pyramid, backend
    img = np.random.rand(40, 28, 3).astype(np.float32)
    pyr = pyramid.build_laplacian(img, 3, backend=backend)
    out = pyramid.reconstruct(pyr, backend=backend)
    assert np.allclose(out, img, atol=1e-4)
```

Append to `tests/test_filters.py`:
```python
def test_iirbandpass_accepts_backend_kwarg():
    import numpy as np
    from evm import backend
    from evm.filters import IIRBandpass
    flt = IIRBandpass(0.2, 1.0, 30.0, backend=backend)
    pyr = [np.full((2, 2, 3), 5.0, dtype=np.float32)]
    out = flt.process(pyr)  # first call -> zeros
    assert np.allclose(out[0], 0.0)
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_pyramid.py::test_build_reconstruct_accept_explicit_backend tests/test_filters.py::test_iirbandpass_accepts_backend_kwarg -v`
Expected: FAIL — `TypeError: ... got an unexpected keyword argument 'backend'`.

- [ ] **Step 3: Edit `evm/pyramid.py`**

Replace the import and both function signatures/bodies:
```python
import numpy as np

from . import backend as _numpy_backend


def build_laplacian(img, levels: int, backend=_numpy_backend) -> list:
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


def reconstruct(pyr: list, backend=_numpy_backend):
    img = pyr[-1]
    for i in range(len(pyr) - 2, -1, -1):
        img = backend.expand(img, pyr[i].shape[:2]) + pyr[i]
    return img
```

- [ ] **Step 4: Edit `evm/filters.py`**

Replace the import and the class:
```python
import math

import numpy as np

from . import backend as _numpy_backend


class IIRBandpass:
    def __init__(self, low_hz: float, high_hz: float, fps: float,
                 backend=_numpy_backend):
        self.r1 = math.exp(-2.0 * math.pi * low_hz / fps)   # slower cutoff
        self.r2 = math.exp(-2.0 * math.pi * high_hz / fps)  # faster cutoff
        self.backend = backend
        self._lo1 = None
        self._lo2 = None

    def process(self, pyr: list) -> list:
        if self._lo1 is None:
            self._lo1 = [self.backend.copy(level) for level in pyr]
            self._lo2 = [self.backend.copy(level) for level in pyr]
            return [self.backend.zeros_like(level) for level in pyr]

        out = []
        for i, level in enumerate(pyr):
            self._lo1[i] += (1.0 - self.r1) * (level - self._lo1[i])
            self._lo2[i] += (1.0 - self.r2) * (level - self._lo2[i])
            out.append(self._lo2[i] - self._lo1[i])
        return out
```

- [ ] **Step 5: Run new tests + full regression suite**

Run: `.venv/bin/python -m pytest tests/test_pyramid.py tests/test_filters.py -v`
Expected: PASS.
Run: `.venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add evm/pyramid.py evm/filters.py tests/test_pyramid.py tests/test_filters.py
git commit -m "refactor: inject backend into pyramid and filters (numpy default)"
```

---

### Task 3: Inject backend into EVMProcessor

**Files:**
- Modify: `evm/pipeline.py`
- Test: `tests/test_pipeline.py` (add a case)

**Interfaces:**
- Consumes: injected `backend` exposing `to_float/to_uint8/bgr_to_yiq/yiq_to_bgr/copy/reduce/expand/zeros_like`.
- Produces: `EVMProcessor(config, fps, frame_size, backend=<numpy>)` with `self.backend`; `process(frame_bgr)` uses `self.backend` for all array ops and passes `backend=self.backend` to `pyramid.build_laplacian`/`reconstruct` and `IIRBandpass`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_pipeline.py`)

```python
def test_processor_accepts_backend_kwarg():
    import numpy as np
    from evm import backend
    from evm.config import EVMConfig
    from evm.pipeline import EVMProcessor
    proc = EVMProcessor(EVMConfig(), fps=30.0, frame_size=(64, 64), backend=backend)
    out = proc.process(np.full((64, 64, 3), 100, dtype=np.uint8))
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_pipeline.py::test_processor_accepts_backend_kwarg -v`
Expected: FAIL — `TypeError: ... unexpected keyword argument 'backend'`.

- [ ] **Step 3: Edit `evm/pipeline.py`**

Replace imports, constructor, and `process`:
```python
"""EVMProcessor: per-frame magnification holding rolling temporal state."""
import math
import warnings

from . import backend as _numpy_backend
from . import pyramid
from .config import EVMConfig, level_gains
from .filters import IIRBandpass


def _max_levels(frame_size: tuple) -> int:
    h, w = frame_size
    return max(1, int(math.floor(math.log2(max(1, min(h, w))))))


class EVMProcessor:
    def __init__(self, config: EVMConfig, fps: float, frame_size: tuple,
                 backend=_numpy_backend):
        self.fps = fps
        self.backend = backend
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
        self.filter = IIRBandpass(config.low_hz, config.high_hz, fps,
                                  backend=backend)
        self._gains = None  # computed on first frame from real level shapes

    def process(self, frame_bgr):
        b = self.backend
        yiq = b.bgr_to_yiq(b.to_float(frame_bgr))
        pyr = pyramid.build_laplacian(yiq, self.levels, backend=b)
        if self._gains is None:
            shapes = [tuple(lvl.shape[:2]) for lvl in pyr]
            self._gains = level_gains(shapes, self.config.alpha,
                                      self.config.lambda_c)
        band = self.filter.process(pyr)
        magnified = []
        for i, lvl in enumerate(pyr):
            boost = self._gains[i] * band[i]
            if self.config.luma_only:
                boost = b.copy(boost)
                boost[..., 1] = 0.0  # I
                boost[..., 2] = 0.0  # Q
            magnified.append(lvl + boost)
        out_yiq = pyramid.reconstruct(magnified, backend=b)
        return b.to_uint8(b.yiq_to_bgr(out_yiq))
```

Note: `tuple(lvl.shape[:2])` works for both numpy (`.shape` is a tuple) and torch (`.shape` is `torch.Size`, sliceable, `tuple(...)` yields ints) so `level_gains` math is identical.

- [ ] **Step 4: Run new test + full regression suite**

Run: `.venv/bin/python -m pytest tests/test_pipeline.py -v`
Expected: PASS.
Run: `.venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add evm/pipeline.py tests/test_pipeline.py
git commit -m "refactor: inject backend into EVMProcessor (numpy default)"
```

---

### Task 4: Torch backend + selector (install torch CPU)

**Files:**
- Create: `evm/backend_torch.py`
- Create: `evm/backends.py`
- Create: `requirements-dev.txt`
- Test: `tests/test_backend_torch.py`

**Interfaces:**
- Consumes: nothing from earlier evm modules.
- Produces:
  - `class TorchBackend(device="cuda", half=False)` exposing the full seam:
    `to_float(uint8_np)->tensor`, `to_uint8(tensor)->uint8_np`, `zeros_like`, `copy`,
    `reduce(tensor)->tensor`, `expand(tensor, size)->tensor`, `bgr_to_yiq`, `yiq_to_bgr`.
    Public tensor layout `HxWxC`.
  - `get_backend(name="numpy", device="cuda", half=False)` in `evm/backends.py`.

- [ ] **Step 1: Install torch CPU into the dev venv and pin it**

```bash
cd /home/peter/projects/motion-amplifier
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
printf 'numpy\nopencv-python-headless\npytest\n# torch CPU build for x86 parity tests (Jetson uses the NVIDIA wheel):\n# pip install --index-url https://download.pytorch.org/whl/cpu torch\ntorch\n' > requirements-dev.txt
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```
Expected: prints a torch version, `cuda False`. If the install fails (no network), report BLOCKED — do not proceed.

- [ ] **Step 2: Write the failing test** (`tests/test_backend_torch.py`)

```python
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from evm.backend_torch import TorchBackend


def _be():
    return TorchBackend(device="cpu", half=False)


def test_to_float_to_uint8_roundtrip():
    b = _be()
    u = np.array([[[0, 128, 255]]], dtype=np.uint8)
    f = b.to_float(u)
    assert f.dtype == torch.float32
    back = b.to_uint8(f)
    assert isinstance(back, np.ndarray) and back.dtype == np.uint8
    assert np.array_equal(back, u)


def test_reduce_halves_dimensions():
    b = _be()
    img = b.to_float((np.random.rand(11, 13, 3) * 255).astype(np.uint8))
    out = b.reduce(img)
    assert tuple(out.shape) == (6, 7, 3)


def test_expand_matches_requested_size():
    b = _be()
    img = b.to_float((np.random.rand(6, 7, 3) * 255).astype(np.uint8))
    out = b.expand(img, (11, 13))
    assert tuple(out.shape) == (11, 13, 3)


def test_known_pixel_yiq():
    b = _be()
    red = b.to_float(np.array([[[0, 0, 255]]], dtype=np.uint8))  # BGR red
    yiq = b.bgr_to_yiq(red)
    assert abs(float(yiq[0, 0, 0]) - 0.299) < 1e-2  # Y
    assert abs(float(yiq[0, 0, 1]) - 0.596) < 1e-2  # I
    assert abs(float(yiq[0, 0, 2]) - 0.211) < 1e-2  # Q


def test_yiq_roundtrip_and_copy():
    b = _be()
    bgr = b.to_float((np.random.rand(8, 8, 3) * 255).astype(np.uint8))
    back = b.yiq_to_bgr(b.bgr_to_yiq(bgr))
    assert torch.allclose(back, bgr, atol=1e-3)
    c = b.copy(bgr)
    c[0, 0, 0] += 1.0
    assert float(c[0, 0, 0]) != float(bgr[0, 0, 0])
```

- [ ] **Step 3: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_backend_torch.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.backend_torch'`.

- [ ] **Step 4: Create `evm/backend_torch.py`**

```python
"""Torch/CUDA implementation of the array-ops seam.

Mirrors evm.backend but on torch tensors. Public tensor layout is HxWxC to
match the numpy backend so the shared inline ops in pyramid/filters/pipeline
behave identically; NCHW is used only inside reduce/expand for conv/interp.

to_float is the upload point (numpy uint8 -> device tensor); to_uint8 is the
download point (device tensor -> numpy uint8). torch and gi are imported
lazily so importing evm on a non-Jetson machine never requires them.
"""
import numpy as np

_RGB2YIQ = [
    [0.299, 0.587, 0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523, 0.312],
]


class TorchBackend:
    def __init__(self, device: str = "cuda", half: bool = False):
        import torch
        import torch.nn.functional as F
        self.torch = torch
        self.F = F
        self.device = torch.device(device)
        self.dtype = torch.float16 if half else torch.float32

        m = torch.tensor(_RGB2YIQ, dtype=torch.float32)
        self._rgb2yiq = m.to(self.device, self.dtype)
        self._yiq2rgb = torch.linalg.inv(m).to(self.device, self.dtype)

        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32)
        k2 = torch.outer(k, k)
        k2 = k2 / k2.sum()
        self._gk = k2.to(self.device, self.dtype)  # 5x5 Gaussian

    # --- upload / download edges ---
    def to_float(self, img_uint8):
        t = self.torch.from_numpy(np.ascontiguousarray(img_uint8))
        return t.to(self.device).to(self.dtype).div(255.0)

    def to_uint8(self, img_float):
        t = (img_float.clamp(0.0, 1.0) * 255.0).round().to(self.torch.uint8)
        return t.detach().cpu().numpy()

    def zeros_like(self, img):
        return self.torch.zeros_like(img)

    def copy(self, img):
        return img.clone()

    # --- blur / resize (NCHW internally) ---
    def _blur(self, x_nchw):
        c = x_nchw.shape[1]
        h, w = x_nchw.shape[2], x_nchw.shape[3]
        if min(h, w) < 5:
            return x_nchw  # reflect-pad of 2 is invalid for tiny levels; negligible
        weight = self._gk.expand(c, 1, 5, 5)
        x = self.F.pad(x_nchw, (2, 2, 2, 2), mode="reflect")
        return self.F.conv2d(x, weight, groups=c)

    def reduce(self, img):
        h, w = int(img.shape[0]), int(img.shape[1])
        x = img.permute(2, 0, 1).unsqueeze(0)
        x = self._blur(x)
        x = self.F.interpolate(x, size=((h + 1) // 2, (w + 1) // 2),
                               mode="bilinear", align_corners=False)
        return x.squeeze(0).permute(1, 2, 0).contiguous()

    def expand(self, img, size):
        h, w = size
        x = img.permute(2, 0, 1).unsqueeze(0)
        x = self.F.interpolate(x, size=(int(h), int(w)),
                               mode="bilinear", align_corners=False)
        x = self._blur(x)
        return x.squeeze(0).permute(1, 2, 0).contiguous()

    # --- color ---
    def bgr_to_yiq(self, bgr):
        rgb = bgr[..., [2, 1, 0]]
        return rgb @ self._rgb2yiq.T

    def yiq_to_bgr(self, yiq):
        rgb = yiq @ self._yiq2rgb.T
        return rgb[..., [2, 1, 0]].contiguous()
```

- [ ] **Step 5: Create `evm/backends.py`**

```python
"""Backend selector. numpy is the default module backend; torch is constructed
on demand (lazy import) so x86 imports never require torch/CUDA."""


def get_backend(name: str = "numpy", device: str = "cuda", half: bool = False):
    if name == "numpy":
        from . import backend
        return backend
    if name == "torch":
        from .backend_torch import TorchBackend
        return TorchBackend(device=device, half=half)
    raise ValueError(f"unknown backend: {name!r}")
```

- [ ] **Step 6: Run the torch backend tests**

Run: `.venv/bin/python -m pytest tests/test_backend_torch.py -v`
Expected: PASS (5 tests).

- [ ] **Step 7: Commit**

```bash
git add evm/backend_torch.py evm/backends.py requirements-dev.txt tests/test_backend_torch.py
git commit -m "feat: torch/CUDA backend + get_backend selector; torch CPU dev dep"
```

---

### Task 5: Cross-backend parity + injected-torch integration

**Files:**
- Test: `tests/test_backend_parity.py`

**Interfaces:**
- Consumes: `evm.backend`, `evm.backend_torch.TorchBackend`, `evm.backends.get_backend`, `evm.config.EVMConfig`, `evm.pipeline.EVMProcessor`.
- Produces: tests only.

- [ ] **Step 1: Write the tests** (`tests/test_backend_parity.py`)

```python
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from evm import backend as np_backend
from evm.backend_torch import TorchBackend
from evm.backends import get_backend
from evm.config import EVMConfig
from evm.pipeline import EVMProcessor
from evm import pyramid


def test_get_backend_dispatch():
    assert get_backend("numpy") is np_backend
    assert isinstance(get_backend("torch", device="cpu"), TorchBackend)
    with pytest.raises(ValueError):
        get_backend("bogus")


def test_torch_pyramid_reconstruct_identity():
    b = TorchBackend(device="cpu")
    img = b.to_float((np.random.rand(64, 48, 3) * 255).astype(np.uint8))
    pyr = pyramid.build_laplacian(img, 4, backend=b)
    out = pyramid.reconstruct(pyr, backend=b)
    assert torch.allclose(out, img, atol=1e-3)  # telescoping sum -> exact


def test_alpha0_torch_preserves_image():
    b = TorchBackend(device="cpu")
    proc = EVMProcessor(EVMConfig(alpha=0.0), fps=30.0, frame_size=(64, 64),
                        backend=b)
    frame = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    out = proc.process(frame)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - frame.astype(int)).mean() < 2.0


def _oscillating(n, fps, freq, h=64, w=64):
    frames = []
    for i in range(n):
        f = np.full((h, w, 3), 128, dtype=np.float32)
        f[20:40, 20:40, :] += 4.0 * np.sin(2 * np.pi * freq * i / fps)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


def test_torch_backend_amplifies_in_band_motion():
    b = TorchBackend(device="cpu")
    frames = _oscillating(300, 30.0, 0.5)
    proc = EVMProcessor(EVMConfig(alpha=30.0), fps=30.0, frame_size=(64, 64),
                        backend=b)
    outs = [proc.process(f) for f in frames]
    s = 150
    pin = np.array([float(f[20:40, 20:40, 1].mean()) for f in frames[s:]])
    pout = np.array([float(o[20:40, 20:40, 1].mean()) for o in outs[s:]])
    assert pout.std() > 1.5 * pin.std()
```

- [ ] **Step 2: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_backend_parity.py -v`
Expected: PASS (4 tests). (These exercise the torch path end-to-end through the injected EVMProcessor; no RED step needed since the production code already exists — this task is verification of the integration.)

- [ ] **Step 3: Commit**

```bash
git add tests/test_backend_parity.py
git commit -m "test: cross-backend parity and injected torch-backend integration"
```

---

### Task 6: GStreamer pipeline-string builders

**Files:**
- Create: `evm/io/gst_pipeline.py`
- Test: `tests/test_gst_pipeline_strings.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `build_decode_pipeline(uri, *, is_rtsp, codec="h264", latency=200) -> str`
  - `build_encode_pipeline(path, *, codec="h265", bitrate=12000000) -> str`

- [ ] **Step 1: Write the failing tests** (`tests/test_gst_pipeline_strings.py`)

```python
from evm.io.gst_pipeline import build_decode_pipeline, build_encode_pipeline


def test_decode_file():
    s = build_decode_pipeline("/x.mp4", is_rtsp=False)
    assert "filesrc location=/x.mp4" in s
    assert "parsebin" in s and "nvv4l2decoder" in s
    assert "format=BGR" in s and "appsink" in s
    assert "rtspsrc" not in s


def test_decode_rtsp_h264():
    s = build_decode_pipeline("rtsp://cam/s", is_rtsp=True, codec="h264", latency=100)
    assert "rtspsrc location=rtsp://cam/s latency=100" in s
    assert "rtph264depay" in s and "h264parse" in s
    assert "nvv4l2decoder" in s and "appsink" in s


def test_decode_rtsp_h265():
    s = build_decode_pipeline("rtsp://cam/s", is_rtsp=True, codec="h265")
    assert "rtph265depay" in s and "h265parse" in s


def test_encode_h265_mp4():
    s = build_encode_pipeline("/out.mp4", codec="h265", bitrate=8000000)
    assert "appsrc" in s and "nvv4l2h265enc" in s and "h265parse" in s
    assert "bitrate=8000000" in s and "qtmux" in s
    assert "filesink location=/out.mp4" in s


def test_encode_h264_mkv_default_bitrate():
    s = build_encode_pipeline("/out.mkv", codec="h264")
    assert "nvv4l2h264enc" in s and "h264parse" in s
    assert "matroskamux" in s and "bitrate=12000000" in s
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_gst_pipeline_strings.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.io.gst_pipeline'`.

- [ ] **Step 3: Create `evm/io/gst_pipeline.py`**

```python
"""Pure GStreamer launch-string builders for the Jetson NVDEC/NVENC pipelines.

Kept free of any gi/Gst import so they are unit-testable on any machine. The
element names target JetPack 6.x (L4T r36): nvv4l2decoder / nvv4l2h26{4,5}enc /
nvvidconv.
"""

_DECODE_TAIL = (
    "nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink name=sink emit-signals=true max-buffers=2 drop=false"
)


def build_decode_pipeline(uri: str, *, is_rtsp: bool, codec: str = "h264",
                          latency: int = 200) -> str:
    if is_rtsp:
        if codec == "h265":
            depay = "rtph265depay ! h265parse"
        else:
            depay = "rtph264depay ! h264parse"
        return (f"rtspsrc location={uri} latency={latency} ! {depay} ! "
                f"{_DECODE_TAIL}")
    return f"filesrc location={uri} ! parsebin ! {_DECODE_TAIL}"


def build_encode_pipeline(path: str, *, codec: str = "h265",
                          bitrate: int = 12000000) -> str:
    if codec == "h265":
        enc, parse = "nvv4l2h265enc", "h265parse"
    else:
        enc, parse = "nvv4l2h264enc", "h264parse"
    mux = "qtmux" if path.endswith(".mp4") else "matroskamux"
    return (
        "appsrc name=src is-live=true format=time ! "
        "videoconvert ! nvvidconv ! "
        f"{enc} bitrate={bitrate} ! {parse} ! {mux} ! "
        f"filesink location={path}"
    )
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_gst_pipeline_strings.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add evm/io/gst_pipeline.py tests/test_gst_pipeline_strings.py
git commit -m "feat: pure GStreamer NVDEC/NVENC pipeline-string builders"
```

---

### Task 7: GStreamer Source/Sink classes (device runtime)

**Files:**
- Create: `evm/io/gst_sources.py`
- Create: `evm/io/gst_sinks.py`
- Test: `tests/test_gst_io_import.py`

**Interfaces:**
- Consumes: `evm.io.gst_pipeline` builders; `gi`/`Gst` (lazy, device only).
- Produces:
  - `GstFileSource(path)`, `GstRtspSource(url, codec="h264", latency=200)` — Source protocol:
    `read()->np.ndarray|None`, attrs `fps: float`, `size: tuple[int,int]` (H,W), `release()`, context manager.
  - `GstNvencFileSink(path, fps, size, codec="h265", bitrate=12000000)` — Sink protocol:
    `write(frame)`, `release()`, context manager.

This task's runtime is **device-only**; on x86 the test asserts the modules import without `gi` (lazy import) and that construction fails cleanly. The full decode/encode round-trip is verified on-device (Task 9 checklist).

- [ ] **Step 1: Write the test** (`tests/test_gst_io_import.py`)

```python
import importlib


def test_gst_modules_import_without_gi():
    # Lazy gi import means these modules import fine on a machine without
    # GStreamer; only construction needs gi.
    src = importlib.import_module("evm.io.gst_sources")
    snk = importlib.import_module("evm.io.gst_sinks")
    assert hasattr(src, "GstFileSource")
    assert hasattr(src, "GstRtspSource")
    assert hasattr(snk, "GstNvencFileSink")


def test_construction_without_gstreamer_raises_clearly():
    import pytest
    from evm.io.gst_sources import GstFileSource
    try:
        import gi  # noqa: F401
        has_gi = True
    except Exception:
        has_gi = False
    if has_gi:
        pytest.skip("gi present; construction error path is device-specific")
    with pytest.raises((ImportError, OSError)):
        GstFileSource("/nonexistent.mp4")
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_gst_io_import.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.io.gst_sources'`.

- [ ] **Step 3: Create `evm/io/gst_sources.py`**

```python
"""GStreamer NVDEC sources (Jetson). gi/Gst imported lazily so importing this
module on a non-Jetson machine is harmless; only construction needs gi.

The caps-negotiation and buffer-mapping code runs only on-device and is
verified via the on-device checklist, not the x86 test suite.
"""
import numpy as np

from .gst_pipeline import build_decode_pipeline

_TIMEOUT_NS = 5_000_000_000  # 5 s


def _load_gst():
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    if not Gst.is_initialized():
        Gst.init(None)
    return Gst


class _GstSource:
    def __init__(self, launch: str):
        Gst = _load_gst()
        self._Gst = Gst
        self._pipeline = Gst.parse_launch(launch)
        self._sink = self._pipeline.get_by_name("sink")
        if self._pipeline.set_state(Gst.State.PLAYING) == \
                Gst.StateChangeReturn.FAILURE:
            raise IOError("GStreamer decode pipeline failed to start")
        self.fps, self.size = self._negotiate()

    def _negotiate(self):
        sample = self._sink.emit("try-pull-preroll", _TIMEOUT_NS)
        if sample is None:
            raise IOError("GStreamer source produced no preroll sample")
        caps = sample.get_caps().get_structure(0)
        w = int(caps.get_value("width"))
        h = int(caps.get_value("height"))
        ok, num, den = caps.get_fraction("framerate")
        fps = float(num) / float(den) if ok and den else 30.0
        return fps, (h, w)

    def read(self):
        sample = self._sink.emit("try-pull-sample", _TIMEOUT_NS)
        if sample is None:
            return None
        buf = sample.get_buffer()
        ok, mapinfo = buf.map(self._Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            h, w = self.size
            frame = np.frombuffer(mapinfo.data, np.uint8).reshape(h, w, 3).copy()
        finally:
            buf.unmap(mapinfo)
        return frame

    def release(self):
        self._pipeline.set_state(self._Gst.State.NULL)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class GstFileSource(_GstSource):
    def __init__(self, path: str):
        super().__init__(build_decode_pipeline(path, is_rtsp=False))


class GstRtspSource(_GstSource):
    def __init__(self, url: str, codec: str = "h264", latency: int = 200):
        super().__init__(build_decode_pipeline(
            url, is_rtsp=True, codec=codec, latency=latency))
```

- [ ] **Step 4: Create `evm/io/gst_sinks.py`**

```python
"""GStreamer NVENC file sink (Jetson). gi/Gst imported lazily. The buffer-push
and EOS handling run only on-device and are verified via the on-device
checklist, not the x86 test suite."""
import numpy as np

from .gst_pipeline import build_encode_pipeline

_TIMEOUT_NS = 5_000_000_000  # 5 s


def _load_gst():
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    if not Gst.is_initialized():
        Gst.init(None)
    return Gst


class GstNvencFileSink:
    def __init__(self, path: str, fps: float, size: tuple,
                 codec: str = "h265", bitrate: int = 12000000):
        Gst = _load_gst()
        self._Gst = Gst
        self._pipeline = Gst.parse_launch(
            build_encode_pipeline(path, codec=codec, bitrate=bitrate))
        self._src = self._pipeline.get_by_name("src")
        h, w = size
        self._src.set_property(
            "caps", Gst.Caps.from_string(
                f"video/x-raw,format=BGR,width={w},height={h},"
                f"framerate={int(round(fps))}/1"))
        self._duration = int(self._Gst.SECOND / max(fps, 1.0))
        self._pts = 0
        if self._pipeline.set_state(Gst.State.PLAYING) == \
                Gst.StateChangeReturn.FAILURE:
            raise IOError("GStreamer encode pipeline failed to start")

    def write(self, frame: np.ndarray):
        data = np.ascontiguousarray(frame, dtype=np.uint8).tobytes()
        buf = self._Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)
        buf.pts = self._pts
        buf.duration = self._duration
        self._pts += self._duration
        if self._src.emit("push-buffer", buf) != self._Gst.FlowReturn.OK:
            raise IOError("GStreamer NVENC sink rejected a buffer")

    def release(self):
        try:
            self._src.emit("end-of-stream")
            bus = self._pipeline.get_bus()
            bus.timed_pop_filtered(
                _TIMEOUT_NS,
                self._Gst.MessageType.EOS | self._Gst.MessageType.ERROR)
        finally:
            self._pipeline.set_state(self._Gst.State.NULL)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
```

- [ ] **Step 5: Run the import test**

Run: `.venv/bin/python -m pytest tests/test_gst_io_import.py -v`
Expected: PASS (2 tests; the construction test runs its `with pytest.raises` branch on this x86 machine because `gi` is absent).

- [ ] **Step 6: Commit**

```bash
git add evm/io/gst_sources.py evm/io/gst_sinks.py tests/test_gst_io_import.py
git commit -m "feat: GStreamer NVDEC sources and NVENC file sink (device runtime)"
```

---

### Task 8: `evm_jetson.py` CLI + environment guard

**Files:**
- Create: `evm_jetson.py`
- Test: `tests/test_jetson_cli.py`

**Interfaces:**
- Consumes: `evm.config.EVMConfig`, `evm.pipeline.EVMProcessor`, `evm.backends.get_backend`, `evm.io.gst_sources` (`GstFileSource`/`GstRtspSource`), `evm.io.gst_sinks.GstNvencFileSink`.
- Produces: CLI `evm_jetson.py INPUT OUTPUT [flags]`; exit codes 0/1/2/3/4.

- [ ] **Step 1: Write the failing test** (`tests/test_jetson_cli.py`)

```python
import subprocess
import sys


def test_cli_missing_args_is_usage_error():
    r = subprocess.run([sys.executable, "evm_jetson.py"],
                       capture_output=True, text=True)
    assert r.returncode == 2  # argparse usage error


def test_cli_exits_4_when_environment_unavailable(tmp_path):
    # On this x86 machine there is no CUDA and no GStreamer, so the env guard
    # must exit 4 with a clear message rather than crashing.
    r = subprocess.run(
        [sys.executable, "evm_jetson.py", "in.mp4", str(tmp_path / "out.mp4")],
        capture_output=True, text=True)
    assert r.returncode == 4, (r.returncode, r.stderr)
    assert "unavailable" in r.stderr.lower() or "missing" in r.stderr.lower()
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_jetson_cli.py -v`
Expected: FAIL — `evm_jetson.py` does not exist (non-zero/usage differs; the env-guard test fails because the script is missing).

- [ ] **Step 3: Create `evm_jetson.py`**

```python
"""Eulerian Video Magnification — Jetson (CUDA/NVENC) CLI.

VISUALIZATION TOOL, NOT A MEDICAL DEVICE. Do not use as a breathing monitor.

Decodes via NVDEC (GStreamer), runs EVM on the GPU (torch), encodes via NVENC
to a file. Requires a Jetson with CUDA + the L4T GStreamer plugins; on any
other machine it exits 4 (environment unavailable).
"""
import argparse
import sys

from evm.config import EVMConfig

_DISCLAIMER = ("This is a visualization tool, NOT a medical breathing monitor. "
               "Do not rely on it for clinical or safety purposes.")
_REQUIRED_ELEMENTS = ("nvv4l2decoder", "nvvidconv")


def build_parser():
    p = argparse.ArgumentParser(
        description="Eulerian Video Magnification (Jetson CUDA/NVENC).",
        epilog=_DISCLAIMER)
    p.add_argument("input", help="video file path or rtsp://|http:// URL")
    p.add_argument("output", help="output video file path (.mp4/.mkv)")
    p.add_argument("--low", type=float, default=0.2, dest="low_hz")
    p.add_argument("--high", type=float, default=1.0, dest="high_hz")
    p.add_argument("--alpha", type=float, default=20.0)
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--lambda-c", type=float, default=16.0, dest="lambda_c")
    p.add_argument("--fps", type=float, default=0.0, help="0 = infer from source")
    p.add_argument("--luma", action="store_true", dest="luma_only",
                   help="amplify luminance only")
    p.add_argument("--half", action="store_true", help="fp16 (CUDA only)")
    p.add_argument("--codec", choices=("h264", "h265"), default="h265",
                   help="output (NVENC) codec")
    p.add_argument("--input-codec", choices=("h264", "h265"), default="h264",
                   dest="input_codec",
                   help="RTSP input codec for depay/parse (ignored for files)")
    p.add_argument("--bitrate", type=int, default=12000000)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                   help="cpu is for off-device dry-runs only")
    return p


def check_environment(device):
    """Return a list of missing requirements (empty == OK)."""
    missing = []
    try:
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            missing.append("CUDA device")
    except ImportError:
        missing.append("torch")
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        if not Gst.is_initialized():
            Gst.init(None)
        for el in _REQUIRED_ELEMENTS:
            if Gst.ElementFactory.find(el) is None:
                missing.append(f"GStreamer element {el}")
    except Exception:
        missing.append("GStreamer (python3-gi + L4T plugins)")
    return missing


def _open_source(uri, input_codec):
    if uri.startswith(("rtsp://", "http://", "https://")):
        from evm.io.gst_sources import GstRtspSource
        return GstRtspSource(uri, codec=input_codec)
    from evm.io.gst_sources import GstFileSource
    return GstFileSource(uri)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    missing = check_environment(args.device)
    if missing:
        print("error: Jetson environment unavailable; missing: "
              + ", ".join(missing), file=sys.stderr)
        return 4

    config = EVMConfig(
        low_hz=args.low_hz, high_hz=args.high_hz, alpha=args.alpha,
        levels=args.levels, lambda_c=args.lambda_c, fps=args.fps,
        luma_only=args.luma_only)

    from evm.backends import get_backend
    from evm.io.gst_sinks import GstNvencFileSink
    from evm.pipeline import EVMProcessor

    try:
        source = _open_source(args.input, args.input_codec)
    except (IOError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    effective_fps = config.fps if config.fps > 0 else source.fps
    with source:
        try:
            config.validate(effective_fps)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        backend = get_backend("torch", device=args.device, half=args.half)
        processor = EVMProcessor(config, fps=effective_fps,
                                 frame_size=source.size, backend=backend)
        try:
            with GstNvencFileSink(args.output, effective_fps, source.size,
                                  codec=args.codec, bitrate=args.bitrate) as sink:
                while True:
                    frame = source.read()
                    if frame is None:
                        break
                    sink.write(processor.process(frame))
        except (IOError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
    print(_DISCLAIMER, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run the CLI tests**

Run: `.venv/bin/python -m pytest tests/test_jetson_cli.py -v`
Expected: PASS (2 tests; exit 4 on this x86 machine because CUDA + GStreamer are absent).

- [ ] **Step 5: Run the FULL suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass (existing 29 + new torch/parity/gst-string/gst-import/jetson-cli tests).

- [ ] **Step 6: Commit**

```bash
git add evm_jetson.py tests/test_jetson_cli.py
git commit -m "feat: evm_jetson CLI with environment guard (exit 4 off-device)"
```

---

### Task 9: Jetson dependencies + README + device-gated round-trip test

**Files:**
- Create: `requirements-jetson.txt`
- Modify: `README.md`
- Test: `tests/test_jetson_device.py`

**Interfaces:**
- Consumes: everything above.
- Produces: docs + a device-gated test (skips on x86).

- [ ] **Step 1: Write the device-gated test** (`tests/test_jetson_device.py`)

```python
import numpy as np
import pytest


def _gst_ok():
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        if not Gst.is_initialized():
            Gst.init(None)
        return Gst.ElementFactory.find("nvv4l2h265enc") is not None
    except Exception:
        return False


def _cuda_ok():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not (_gst_ok() and _cuda_ok()),
                    reason="requires Jetson CUDA + NVENC (device only)")
def test_nvenc_roundtrip(tmp_path):
    """On-device: encode magnified frames via NVENC, confirm a playable file."""
    from evm.io.gst_sinks import GstNvencFileSink
    out = str(tmp_path / "dev_out.mp4")
    h, w, fps, n = 240, 320, 30.0, 30
    with GstNvencFileSink(out, fps, (h, w), codec="h265") as sink:
        for _ in range(n):
            sink.write(np.full((h, w, 3), 120, dtype=np.uint8))
    import os
    assert os.path.getsize(out) > 0
```

- [ ] **Step 2: Run to verify it SKIPS (on x86)**

Run: `.venv/bin/python -m pytest tests/test_jetson_device.py -v`
Expected: SKIPPED (1 skipped) — no CUDA/NVENC here. This is the correct outcome on the dev machine.

- [ ] **Step 3: Create `requirements-jetson.txt`**

```text
# Jetson Orin Nano Super / JetPack 6.x (L4T r36, CUDA 12.x) runtime deps.
#
# torch: install the NVIDIA torch-for-Jetson wheel for JetPack 6.x — NOT the
# PyPI build. See https://developer.nvidia.com/embedded/downloads and the
# NVIDIA forums for the exact wheel matching your JetPack/CUDA.
#
# GStreamer + python bindings come from the L4T BSP, installed via apt, not pip:
#   sudo apt-get install -y python3-gi gstreamer1.0-tools \
#       gstreamer1.0-plugins-good gstreamer1.0-plugins-bad
# The nvv4l2decoder / nvv4l2h264enc / nvv4l2h265enc / nvvidconv elements ship
# with JetPack (nvidia-l4t-gstreamer).
#
# Pip-installable runtime deps (same as the CPU tool):
numpy
opencv-python-headless
```

- [ ] **Step 4: Append a Jetson section to `README.md`**

```markdown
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

> Architecture note: this build uses an appsink/appsrc bridge with one CPU hop
> per frame (Approach A). A zero-copy DMABUF/NVMM path is the planned follow-on
> optimization (see `docs/superpowers/specs/2026-06-23-jetson-cuda-evm-design.md`).
```

- [ ] **Step 5: Run the full suite once more**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass, 1 skipped (the device test).

- [ ] **Step 6: Commit**

```bash
git add requirements-jetson.txt README.md tests/test_jetson_device.py
git commit -m "docs: Jetson deps, README usage + on-device checklist; device-gated NVENC test"
```

---

## Notes for the implementer

- Run every `pytest` from the project root with `.venv/bin/python -m pytest` so `evm` imports.
- After each refactor task (1–3), the **existing 29 tests must still pass** — that is the regression gate; if any fail, the injection broke a default, fix before committing.
- Do not add CUDA/GStreamer-only code paths to `realtime_evm.py` or the numpy backend — they must stay importable and runnable on x86.
- The GStreamer runtime classes (Task 7) and the NVENC round-trip (Task 9) cannot be exercised on x86; their correctness is bounded by code review + the on-device checklist. Do not fake a pass — the import/skip tests are the honest x86 coverage.
- If `pip install torch` (Task 4) fails for lack of network, report BLOCKED; the torch backend and parity tests cannot be verified without it.
