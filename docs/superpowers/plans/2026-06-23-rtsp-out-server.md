# NVENC RTSP-Out Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the magnified Jetson video as a pullable NVENC RTSP stream via a `GstRtspServerSink` that conforms to the existing `Sink` protocol, selected when the CLI OUTPUT is an `rtsp://` URL.

**Architecture:** A new `GstRtspServerSink` wraps a `GstRtspServer.RTSPServer` whose shared media factory runs `appsrc → NVENC → rtppay`; a daemon thread pumps a `GLib.MainLoop` on a thread-default context; `write()` pushes BGR buffers into the appsrc captured on `media-configure`, dropping when no client is connected. A pure factory-launch builder and a pure `rtsp://` URL parser are unit-tested on x86; the serving runtime is device-gated.

**Tech Stack:** Python 3.12; GStreamer `GstRtspServer`/`GLib` (gi, device only, lazy-imported); reuses existing `evm/io/gst_pipeline.py` builder patterns and the `Sink` protocol.

## Global Constraints

- This cycle delivers **only the RTSP-out server**. ONVIF (#3) and zero-copy (#2) are deferred (see spec).
- Target Jetson Orin Nano Super / JetPack 6.x: `nvv4l2h264enc`/`nvv4l2h265enc`, `rtph264pay`/`rtph265pay`, plus `GstRtspServer` (apt `gstreamer1.0-rtsp-server` + `gir1.2-gst-rtsp-server-1.0`).
- **Lazy-import** `gi`/`GstRtspServer`/`GLib` (inside `_load_rtsp_server` / `__init__`) so `evm/io/gst_rtsp_sink.py` imports on x86; `parse_rtsp_out_url` and `build_rtsp_factory_launch` must be **pure** (no gi).
- `GstRtspServerSink` conforms to the Sink protocol: `write(frame)`, `release()`, context manager — drops into the existing `EVMProcessor` loop.
- Serving thread MUST create a `GLib.MainContext`, `push_thread_default` it, attach the server, and run the loop on it (not the default context).
- `write()` **drops** frames when no live appsrc (no client connected / not PLAYING); a non-OK push clears the appsrc slot (treat as disconnected) instead of raising.
- CLI: OUTPUT scheme-sniff — `rtsp://` → `GstRtspServerSink` (port/mount from URL, default port 8554); else → existing `GstNvencFileSink`. Reuse `--codec`/`--bitrate`; no new flags.
- Exit codes unchanged: 0 ok; 1 source open; 2 config/URL validation; 3 sink/IO; 4 environment unavailable (now also when an `rtsp://` output is requested but `GstRtspServer` is missing).
- Default codec h265, bitrate 12000000.
- TDD; run tests via `.venv/bin/python -m pytest ...` from the project root. Full suite is currently 61 passed + 1 skipped — regression gate.

---

## File Structure

- `evm/io/gst_pipeline.py` — **modify**: add `build_rtsp_factory_launch`.
- `evm/io/gst_rtsp_sink.py` — **create**: `parse_rtsp_out_url` (pure), `_load_rtsp_server` (lazy gi), `GstRtspServerSink`.
- `evm_jetson.py` — **modify**: `wants_rtsp_output`, `_open_sink`, env-guard `want_rtsp`, OUTPUT sniff in `main`.
- `tests/test_gst_rtsp_sink.py` — **create**: builder, parser, import, construction-raises.
- `tests/test_jetson_cli.py` — **modify**: rtsp-output selection + exit-4 regression.
- `tests/test_rtsp_out_device.py` — **create**: device-gated server+client round-trip.
- `requirements-jetson.txt`, `README.md` — **modify**.

---

### Task 1: `build_rtsp_factory_launch` (pure builder)

**Files:**
- Modify: `evm/io/gst_pipeline.py`
- Test: `tests/test_gst_rtsp_sink.py` (create; builder cases)

**Interfaces:**
- Consumes: existing `_SUPPORTED_CODECS` in `gst_pipeline.py`.
- Produces: `build_rtsp_factory_launch(*, codec="h265", bitrate=12000000) -> str` — an `RTSPMediaFactory` launch string wrapped in `( … )` with `appsrc name=src` and `rtph26{4,5}pay name=pay0 pt=96`.

- [ ] **Step 1: Write the failing test** (`tests/test_gst_rtsp_sink.py`)

```python
from evm.io.gst_pipeline import build_rtsp_factory_launch
import pytest


def test_factory_launch_h265():
    s = build_rtsp_factory_launch(codec="h265", bitrate=8000000)
    assert s.startswith("(") and s.endswith(")")
    assert "appsrc name=src" in s and "is-live=true" in s
    assert "nvv4l2h265enc" in s and "bitrate=8000000" in s
    assert "rtph265pay name=pay0" in s and "pt=96" in s


def test_factory_launch_h264_default_bitrate():
    s = build_rtsp_factory_launch(codec="h264")
    assert "nvv4l2h264enc" in s and "rtph264pay name=pay0" in s
    assert "bitrate=12000000" in s


def test_factory_launch_rejects_unknown_codec():
    with pytest.raises(ValueError):
        build_rtsp_factory_launch(codec="av1")
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_gst_rtsp_sink.py -v`
Expected: FAIL — `ImportError: cannot import name 'build_rtsp_factory_launch'`.

- [ ] **Step 3: Add to `evm/io/gst_pipeline.py`** (append after `build_encode_pipeline`)

```python
def build_rtsp_factory_launch(*, codec: str = "h265",
                              bitrate: int = 12000000) -> str:
    """Launch string for a GstRtspServer media factory: appsrc -> NVENC ->
    RTP payloader. Wrapped in ( ) as the factory requires; appsrc is named
    'src' and the payloader 'pay0' (the RTSP server's required pad name)."""
    if codec not in _SUPPORTED_CODECS:
        raise ValueError(f"unsupported codec: {codec!r}")
    if codec == "h265":
        enc, pay = "nvv4l2h265enc", "rtph265pay"
    else:
        enc, pay = "nvv4l2h264enc", "rtph264pay"
    return (
        "( appsrc name=src is-live=true format=time ! "
        "videoconvert ! nvvidconv ! "
        f"{enc} bitrate={bitrate} ! {pay} name=pay0 pt=96 )"
    )
```

- [ ] **Step 4: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_gst_rtsp_sink.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add evm/io/gst_pipeline.py tests/test_gst_rtsp_sink.py
git commit -m "feat: RTSP media-factory launch-string builder"
```

---

### Task 2: `GstRtspServerSink` + `parse_rtsp_out_url`

**Files:**
- Create: `evm/io/gst_rtsp_sink.py`
- Test: `tests/test_gst_rtsp_sink.py` (add parser + import + construction cases)

**Interfaces:**
- Consumes: `evm.io.gst_pipeline.build_rtsp_factory_launch`; `gi`/`GstRtspServer`/`GLib` (lazy).
- Produces:
  - `parse_rtsp_out_url(url: str) -> tuple[int, str]` — `(port, mount)`; port defaults 8554; raises `ValueError` on non-`rtsp://` scheme or empty mount.
  - `GstRtspServerSink(mount, fps, size, codec="h265", bitrate=12000000, port=8554)` — Sink protocol (`write`, `release`, context manager).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_gst_rtsp_sink.py`)

```python
def test_parse_rtsp_out_url_with_port():
    from evm.io.gst_rtsp_sink import parse_rtsp_out_url
    assert parse_rtsp_out_url("rtsp://0.0.0.0:9000/cam") == (9000, "cam")


def test_parse_rtsp_out_url_default_port():
    from evm.io.gst_rtsp_sink import parse_rtsp_out_url
    assert parse_rtsp_out_url("rtsp://host/evm") == (8554, "evm")


def test_parse_rtsp_out_url_rejects_non_rtsp():
    from evm.io.gst_rtsp_sink import parse_rtsp_out_url
    with pytest.raises(ValueError):
        parse_rtsp_out_url("http://host/evm")


def test_parse_rtsp_out_url_rejects_empty_mount():
    from evm.io.gst_rtsp_sink import parse_rtsp_out_url
    with pytest.raises(ValueError):
        parse_rtsp_out_url("rtsp://host/")


def test_gst_rtsp_sink_module_imports_without_gi():
    import importlib
    m = importlib.import_module("evm.io.gst_rtsp_sink")
    assert hasattr(m, "GstRtspServerSink")
    assert hasattr(m, "parse_rtsp_out_url")


def test_gst_rtsp_sink_construction_without_gi_raises():
    from evm.io.gst_rtsp_sink import GstRtspServerSink
    try:
        import gi  # noqa: F401
        has_gi = True
    except Exception:
        has_gi = False
    if has_gi:
        pytest.skip("gi present; construction path is device-specific")
    with pytest.raises((ImportError, ValueError, OSError)):
        GstRtspServerSink("evm", 30.0, (64, 64))
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_gst_rtsp_sink.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.io.gst_rtsp_sink'`.

- [ ] **Step 3: Create `evm/io/gst_rtsp_sink.py`**

```python
"""GStreamer RTSP-out server sink (Jetson). Publishes magnified frames as a
pullable RTSP stream via NVENC.

gi/GstRtspServer/GLib are imported lazily (in _load_rtsp_server, called from
__init__), so this module imports on x86 and parse_rtsp_out_url is usable
without GStreamer. The serving runtime is device-only and verified by the
on-device checklist, not the x86 test suite.
"""
import threading
from urllib.parse import urlparse

import numpy as np

from .gst_pipeline import build_rtsp_factory_launch

_JOIN_TIMEOUT_S = 5.0


def parse_rtsp_out_url(url: str) -> tuple:
    """Parse an rtsp:// OUTPUT URL into (port, mount).

    The host is informational (the server binds all interfaces). Port defaults
    to 8554. Raises ValueError on a non-rtsp scheme or a missing/empty mount.
    """
    parsed = urlparse(url)
    if parsed.scheme != "rtsp":
        raise ValueError(f"not an rtsp:// URL: {url!r}")
    port = parsed.port or 8554
    mount = parsed.path.lstrip("/").strip()
    if not mount:
        raise ValueError(f"rtsp output URL has no mount path: {url!r}")
    return port, mount


def _load_rtsp_server():
    import gi
    gi.require_version("Gst", "1.0")
    gi.require_version("GstRtspServer", "1.0")
    from gi.repository import Gst, GstRtspServer, GLib
    if not Gst.is_initialized():
        Gst.init(None)
    return Gst, GstRtspServer, GLib


class GstRtspServerSink:
    def __init__(self, mount: str, fps: float, size: tuple,
                 codec: str = "h265", bitrate: int = 12000000,
                 port: int = 8554):
        Gst, GstRtspServer, GLib = _load_rtsp_server()
        self._Gst = Gst
        self._GLib = GLib
        h, w = size
        self._caps_str = (f"video/x-raw,format=BGR,width={w},height={h},"
                          f"framerate={int(round(fps))}/1")
        self._duration = int(Gst.SECOND / max(fps, 1.0))
        self._pts = 0
        self._appsrc = None
        self._lock = threading.Lock()
        self._loop = None

        self._factory = GstRtspServer.RTSPMediaFactory()
        self._factory.set_launch(
            build_rtsp_factory_launch(codec=codec, bitrate=bitrate))
        self._factory.set_shared(True)
        self._factory.connect("media-configure", self._on_media_configure)

        self._server = GstRtspServer.RTSPServer()
        self._server.set_service(str(port))
        self._server.get_mount_points().add_factory("/" + mount, self._factory)

        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        ctx = self._GLib.MainContext()
        ctx.push_thread_default()
        try:
            self._server.attach(ctx)
            self._loop = self._GLib.MainLoop.new(ctx, False)
            self._loop.run()
        finally:
            ctx.pop_thread_default()

    def _on_media_configure(self, factory, media):
        appsrc = media.get_element().get_by_name("src")
        if appsrc is not None:
            appsrc.set_property(
                "caps", self._Gst.Caps.from_string(self._caps_str))
        with self._lock:
            self._appsrc = appsrc
            self._pts = 0

    def write(self, frame: np.ndarray):
        with self._lock:
            appsrc = self._appsrc
        if appsrc is None:
            return  # no client connected -> drop (real-time stream)
        data = np.ascontiguousarray(frame, dtype=np.uint8).tobytes()
        buf = self._Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)
        with self._lock:
            buf.pts = self._pts
            buf.duration = self._duration
            self._pts += self._duration
        if appsrc.emit("push-buffer", buf) != self._Gst.FlowReturn.OK:
            with self._lock:
                if self._appsrc is appsrc:
                    self._appsrc = None  # client gone -> drop until reconnect

    def release(self):
        try:
            if self._loop is not None:
                self._loop.quit()
            if self._thread.is_alive():
                self._thread.join(timeout=_JOIN_TIMEOUT_S)
        finally:
            with self._lock:
                self._appsrc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
```

- [ ] **Step 4: Run to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_gst_rtsp_sink.py -v`
Expected: PASS (9 total in this file; the construction test exercises the raises-branch on x86 because `gi` is absent).

- [ ] **Step 5: Run the full suite (regression)**

Run: `.venv/bin/python -m pytest -q`
Expected: all prior pass + new (was 61 passed, 1 skipped).

- [ ] **Step 6: Commit**

```bash
git add evm/io/gst_rtsp_sink.py tests/test_gst_rtsp_sink.py
git commit -m "feat: GstRtspServerSink + rtsp:// output URL parser"
```

---

### Task 3: Wire RTSP output into `evm_jetson.py`

**Files:**
- Modify: `evm_jetson.py`
- Test: `tests/test_jetson_cli.py` (add cases)

**Interfaces:**
- Consumes: `evm.io.gst_rtsp_sink` (`GstRtspServerSink`, `parse_rtsp_out_url`); existing `GstNvencFileSink`.
- Produces:
  - `wants_rtsp_output(output: str) -> bool` — True iff `output` starts with `rtsp://`.
  - `_open_sink(output, fps, size, codec, bitrate)` — returns the right sink (RTSP server vs file), raising `ValueError` on a malformed rtsp URL.
  - `check_environment(device, want_rtsp=False)` — adds the `GstRtspServer` probe when `want_rtsp`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_jetson_cli.py`)

```python
def test_wants_rtsp_output_detection():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        "evm_jetson",
        str(pathlib.Path(__file__).resolve().parent.parent / "evm_jetson.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.wants_rtsp_output("rtsp://0.0.0.0:8554/evm") is True
    assert mod.wants_rtsp_output("/tmp/out.mp4") is False


def test_cli_rtsp_output_still_env_guarded(tmp_path):
    # On x86 (no CUDA/GStreamer) an rtsp:// output must still hit the env guard
    # and exit 4 — the new sink selection must not crash or bypass the guard.
    import subprocess, sys, pathlib
    script = str(pathlib.Path(__file__).resolve().parent.parent / "evm_jetson.py")
    r = subprocess.run(
        [sys.executable, script, "rtsp://cam/in", "rtsp://0.0.0.0:8554/evm"],
        capture_output=True, text=True)
    assert r.returncode == 4, (r.returncode, r.stderr)
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_jetson_cli.py::test_wants_rtsp_output_detection -v`
Expected: FAIL — `AttributeError: module 'evm_jetson' has no attribute 'wants_rtsp_output'`.

- [ ] **Step 3: Edit `evm_jetson.py`**

Update the OUTPUT help text:
```python
    p.add_argument("output",
                   help="output: video file path (.mp4/.mkv) or "
                        "rtsp://[host][:port]/mount to serve an RTSP stream")
```

Replace `check_environment` with the `want_rtsp` variant:
```python
def check_environment(device, want_rtsp=False):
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
        if want_rtsp:
            try:
                gi.require_version("GstRtspServer", "1.0")
                from gi.repository import GstRtspServer  # noqa: F401
            except (ValueError, ImportError):
                missing.append("GStreamer RTSP server (gst-rtsp-server)")
    except Exception:
        missing.append("GStreamer (python3-gi + L4T plugins)")
    return missing
```

Add the helpers (after `_open_source`):
```python
def wants_rtsp_output(output: str) -> bool:
    return output.startswith("rtsp://")


def _open_sink(output, fps, size, codec, bitrate):
    if wants_rtsp_output(output):
        from evm.io.gst_rtsp_sink import GstRtspServerSink, parse_rtsp_out_url
        port, mount = parse_rtsp_out_url(output)  # ValueError -> exit 2
        return GstRtspServerSink(mount, fps, size, codec=codec,
                                 bitrate=bitrate, port=port)
    from evm.io.gst_sinks import GstNvencFileSink
    return GstNvencFileSink(output, fps, size, codec=codec, bitrate=bitrate)
```

Update `main`: pass `want_rtsp` to the guard, and select the sink (distinguishing URL-validation exit 2 from sink/IO exit 3):
```python
def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    missing = check_environment(args.device,
                                want_rtsp=wants_rtsp_output(args.output))
    if missing:
        print("error: Jetson environment unavailable; missing: "
              + ", ".join(missing), file=sys.stderr)
        return 4

    config = EVMConfig(
        low_hz=args.low_hz, high_hz=args.high_hz, alpha=args.alpha,
        levels=args.levels, lambda_c=args.lambda_c, fps=args.fps,
        luma_only=args.luma_only)

    from evm.backends import get_backend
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
            sink = _open_sink(args.output, effective_fps, source.size,
                              args.codec, args.bitrate)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        except (IOError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
        try:
            with sink:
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
```

- [ ] **Step 4: Run the CLI tests + full suite**

Run: `.venv/bin/python -m pytest tests/test_jetson_cli.py -v`
Expected: PASS (existing + 2 new).
Run: `.venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add evm_jetson.py tests/test_jetson_cli.py
git commit -m "feat: select RTSP-out sink on rtsp:// output; env-guard the rtsp server"
```

---

### Task 4: Device-gated test + deps + README

**Files:**
- Create: `tests/test_rtsp_out_device.py`
- Modify: `requirements-jetson.txt`, `README.md`

**Interfaces:**
- Consumes: everything above.
- Produces: a device-gated round-trip test (skips on x86) + docs.

- [ ] **Step 1: Write the device-gated test** (`tests/test_rtsp_out_device.py`)

```python
import numpy as np
import pytest


def _rtsp_ready():
    try:
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstRtspServer", "1.0")
        from gi.repository import Gst, GstRtspServer  # noqa: F401
        if not Gst.is_initialized():
            Gst.init(None)
        return Gst.ElementFactory.find("nvv4l2h265enc") is not None
    except Exception:
        return False


@pytest.mark.skipif(not _rtsp_ready(),
                    reason="requires Jetson GStreamer + NVENC + GstRtspServer")
def test_rtsp_sink_starts_and_accepts_writes():
    """On-device: the sink starts a server and accepts writes without error
    (full client-pull verification is in the on-device checklist)."""
    from evm.io.gst_rtsp_sink import GstRtspServerSink
    with GstRtspServerSink("evmtest", 30.0, (64, 64), codec="h265",
                           port=18554) as sink:
        for _ in range(10):
            sink.write(np.full((64, 64, 3), 120, dtype=np.uint8))  # dropped pre-client
```

- [ ] **Step 2: Run to verify it SKIPS on x86**

Run: `.venv/bin/python -m pytest tests/test_rtsp_out_device.py -v`
Expected: SKIPPED (1 skipped) — no GStreamer/NVENC/GstRtspServer here.

- [ ] **Step 3: Update `requirements-jetson.txt`** — add the RTSP server packages to the apt note.

Find the apt install line and extend it so it reads:
```text
#   sudo apt-get install -y python3-gi gstreamer1.0-tools \
#       gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
#       gstreamer1.0-rtsp-server gir1.2-gst-rtsp-server-1.0
```
And add a line under the GStreamer note:
```text
# RTSP-out (serving the magnified stream) additionally needs the GStreamer
# RTSP server bindings: gstreamer1.0-rtsp-server + gir1.2-gst-rtsp-server-1.0.
```

- [ ] **Step 4: Append an RTSP-out subsection to the Jetson section of `README.md`**

```markdown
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
```

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass, +1 skipped (device test) on top of the prior skip.

- [ ] **Step 6: Commit**

```bash
git add tests/test_rtsp_out_device.py requirements-jetson.txt README.md
git commit -m "docs: RTSP-out deps + README usage/checklist; device-gated sink test"
```

---

## Notes for the implementer

- Run every `pytest` from the project root with `.venv/bin/python -m pytest` so `evm` imports.
- Keep `parse_rtsp_out_url` and `build_rtsp_factory_launch` **pure** (no gi) — they are the x86-verifiable core. Only `_load_rtsp_server`/`GstRtspServerSink.__init__` may touch gi.
- The serving runtime (`_serve`, `_on_media_configure`, push-buffer) cannot be exercised on x86; transcribe it carefully — its correctness is bounded by review + the on-device checklist. Do not add faked/mocked tests that pretend to run the server.
- The env guard runs before sink construction, so on x86 an `rtsp://` output exits 4 (not 2); the malformed-URL → exit-2 path is therefore device-only at the CLI level but the parser itself is unit-tested directly.
