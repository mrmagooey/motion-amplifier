# NVENC RTSP-Out Server — Design

**Date:** 2026-06-23
**Status:** Approved (autonomous design via auto-develop; coherence-reviewed)
**Depends on:** the Jetson CUDA EVM port (`docs/superpowers/specs/2026-06-23-jetson-cuda-evm-design.md`), on `master`.

## Scope note (what this cycle delivers)

The Jetson spec listed three future components. This cycle delivers **only #1,
the NVENC RTSP-out server**. The other two are deliberately deferred, with
rationale, and are each their own next cycle:

- **#3 ONVIF wrapping — deferred to its own cycle.** Its entire job is to expose
  *the RTSP-out stream* (URL) to UniFi Protect via ONVIF discovery/adoption, so
  it can only be built and tested once the RTSP-out server exists. It is a large,
  independent WS-Discovery + SOAP subsystem; sequencing it after #1 is the
  foundational-first decomposition.
- **#2 Zero-copy DMABUF/NVMM — deferred.** The Jetson spec gates it on on-device
  measurement ("removing the CPU hop once measured"), which we do not have.
  Building it blind, before profiling, is premature optimization.

## Purpose

Publish the magnified video as a **pullable RTSP stream** from the Jetson,
hardware-encoded via NVENC, so other systems (a viewer, or later an ONVIF
bridge into UniFi Protect) can consume it live — replacing the file output with
a network stream. It plugs in behind the **existing `Sink` protocol**, so the
`EVMProcessor` frame loop is unchanged.

Still a **visualization tool, not a medical breathing monitor** — disclaimer
carries over.

## Target environment (inherited, pinned)

Jetson Orin Nano Super, JetPack 6.x (L4T r36, CUDA 12.x). GStreamer
`nvv4l2h264enc`/`nvv4l2h265enc`/`nvvidconv` (NVENC) plus the **RTSP server
bindings** (`GstRtspServer`, from `gstreamer1.0-rtsp-server` /
`gir1.2-gst-rtsp-server-1.0`) and `GLib`. As with the rest of the Jetson code,
this is developed **blind** on x86 (no GPU/GStreamer): pure builders and the
URL parser are unit-tested on x86; the live serving path is device-gated and
covered by an on-device checklist.

## Architecture

### `GstRtspServerSink` (the Sink)

A new class in `evm/io/gst_rtsp_sink.py` conforming to the project's `Sink`
protocol — `write(frame)`, `release()`, context manager — so it drops into the
existing loop exactly where `GstNvencFileSink` does.

`GstRtspServerSink(mount, fps, size, codec="h265", bitrate=12000000, port=8554)`:

- Lazily loads `Gst`, `GstRtspServer`, and `GLib` (a `_load_rtsp_server()`
  helper analogous to the existing `_gst.load_gst`; **gi is imported inside the
  function, never at module top level**, so the module imports on x86).
- Builds a **shared** `GstRtspServer.RTSPMediaFactory` whose launch string is
  produced by `build_rtsp_factory_launch(codec, bitrate)` (below), mounts it at
  `/<mount>` on an `RTSPServer` bound to `port`, attaches the server to a
  `GLib.MainContext`.
- Starts a **daemon thread** that: creates a fresh `GLib.MainContext`,
  `push_thread_default`s it, attaches the RTSP server to it, then runs a
  `GLib.MainLoop` on that context. (Owning a thread-default context inside the
  serving thread avoids conflicting with any other GLib usage / the default
  context — an explicit requirement, not incidental.)
- Connects the factory's `media-configure` signal to capture the live `appsrc`
  (named `src`) from the constructed media, and sets the appsrc caps
  (`video/x-raw,format=BGR,width=…,height=…,framerate=…/1`). On each new client
  (shared factory reuses one media; reconnect after teardown fires
  `media-configure` again) the captured appsrc reference is replaced.
- Tracks the live appsrc in a thread-safe slot (set on `media-configure`,
  cleared when the media transitions away from PLAYING / on unprepared).

`write(frame)`:
- If there is **no live appsrc** (no client has connected yet, or the media is
  not PLAYING), **drop the frame** and return — a live stream is real-time; we
  do not buffer stale frames. (Documented behavior.)
- Otherwise build a `Gst.Buffer` from the BGR bytes (same PTS/duration scheme as
  `GstNvencFileSink`), `emit("push-buffer")`, and on a non-OK flow return, clear
  the live-appsrc slot (treat as disconnected) rather than raising — a client
  dropping mid-stream must not crash the magnifier.

`release()`:
- Quit the `GLib.MainLoop`, join the daemon thread, tear the server down. Always
  runs via the context manager, even on exception.

### Pipeline-string builder

Add to `evm/io/gst_pipeline.py`, consistent with the existing builders and
reusing the same guards:

```
build_rtsp_factory_launch(*, codec="h265", bitrate=12000000) -> str
```
returns:
```
( appsrc name=src is-live=true format=time !
  videoconvert ! nvvidconv ! nvv4l2h265enc bitrate=12000000 !
  rtph265pay name=pay0 pt=96 )
```
(h264 → `nvv4l2h264enc` + `rtph264pay`). It reuses the existing
`_SUPPORTED_CODECS` validation (raise `ValueError` on unknown codec). No
untrusted string is interpolated (codec is from a fixed set; bitrate is an int),
so the metacharacter guard is not needed here, but the codec check is.

### OUTPUT URL parsing + CLI wiring

Add a pure helper (in `gst_rtsp_sink.py`):
```
parse_rtsp_out_url(url: str) -> tuple[int, str]   # (port, mount)
```
- Accepts `rtsp://[host][:port]/mount`. Returns `(port or 8554, mount)`.
- The host is informational (the server binds all interfaces); a missing mount
  or an empty/whitespace mount → `ValueError`. A non-`rtsp://` scheme →
  `ValueError` (callers only call it after a scheme check).

`evm_jetson.py`: scheme-sniff the OUTPUT positional arg:
- `rtsp://…` → `parse_rtsp_out_url` → `GstRtspServerSink(mount, fps, size,
  codec, bitrate, port)`. A malformed RTSP URL raises `ValueError` → the CLI
  prints a clear error and returns exit **2** (config error), consistent with
  the existing validation exit code.
- otherwise → the existing `GstNvencFileSink` (unchanged).

The `GstRtspServer` element is added to the environment-guard probe set
(`_REQUIRED_ELEMENTS` already checks decoder/encoder; add a check that
`GstRtspServer` is importable when the output is an RTSP URL) so an off-device
or missing-rtsp-server box still exits **4** with a clear message rather than
failing deep in the sink.

No new flags: port/mount come from the OUTPUT URL; `--codec`/`--bitrate` are
reused. (YAGNI.)

## Error handling

- Module import never requires gi (lazy). Constructing `GstRtspServerSink`
  loads gi/GstRtspServer and therefore **raises on a machine without them**
  (same pattern as `GstNvencFileSink`).
- Malformed RTSP OUTPUT URL → `ValueError` → CLI exit 2.
- `GstRtspServer` bindings missing / server fails to bind the port → `IOError`
  → CLI exit 3.
- A client disconnecting mid-stream must not crash `write()` — a non-OK
  push-buffer clears the live-appsrc slot and drops frames until reconnect.
- `release()` tears down deterministically via the context manager.

## Testing strategy

**x86 (real tests):**
- `build_rtsp_factory_launch`: correct element chain for h264/h265
  (`nvv4l2h26{4,5}enc`, `rtph26{4,5}pay name=pay0`, `appsrc name=src`, bitrate
  interpolated); unknown codec → `ValueError`.
- `parse_rtsp_out_url`: `rtsp://host:9000/cam` → `(9000, "cam")`;
  `rtsp://host/cam` → `(8554, "cam")`; missing/empty mount → `ValueError`;
  non-rtsp scheme → `ValueError`.
- `gst_rtsp_sink` module imports on x86 without gi; constructing
  `GstRtspServerSink` without gi raises (gi loaded in `__init__`).
- CLI: an `rtsp://` OUTPUT selects the RTSP sink path — verified at the level
  that does not require gi (e.g. the scheme-sniff + URL-parse selection logic is
  unit-testable); a malformed `rtsp://` OUTPUT → exit 2. (On x86 the full RTSP
  run still exits 4 via the env guard; that exit-4 path is tested.)

**Device-gated (skipif no CUDA/GStreamer/GstRtspServer):**
- Start `GstRtspServerSink`, push N frames, pull from
  `rtsp://127.0.0.1:<port>/<mount>` with a GStreamer client and confirm frames
  decode. Skips cleanly on x86.

**On-device verification checklist (README):**
- `evm_jetson.py rtsp://CAM rtsp://0.0.0.0:8554/evm --codec h265` → pull
  `rtsp://<jetson-ip>:8554/evm` in VLC/ffplay; confirm magnified motion.
- Multiple simultaneous clients (shared factory) both receive the stream.
- Client connect-after-start, and disconnect/reconnect, behave (frames drop
  before first client; resume on reconnect; magnifier never crashes).
- Watch `tegrastats`; compare latency/bitrate vs the file path.

## Dependencies

Jetson runtime adds (to `requirements-jetson.txt` notes): the GStreamer RTSP
server bindings — `gstreamer1.0-rtsp-server` and
`gir1.2-gst-rtsp-server-1.0` (apt, from the L4T/Ubuntu repos; not pip). No new
x86/dev dependency (builders + parser are pure; gi is device-only).

## File structure

- `evm/io/gst_rtsp_sink.py` — **new**: `GstRtspServerSink`, `parse_rtsp_out_url`,
  `_load_rtsp_server` (lazy gi/GstRtspServer/GLib).
- `evm/io/gst_pipeline.py` — **modified**: add `build_rtsp_factory_launch`.
- `evm_jetson.py` — **modified**: OUTPUT scheme-sniff → RTSP sink vs file sink;
  env-guard checks GstRtspServer for the RTSP path.
- `tests/` — **new** `test_gst_rtsp_sink.py` (builder, URL parser, import,
  construction-raises); device-gated `test_rtsp_out_device.py`; CLI selection
  cases added to `tests/test_jetson_cli.py`.
- `README.md` — **modified**: RTSP-out usage + on-device checklist.

## Deferred (noted, not built here)

- **ONVIF wrapping (#3)** — next cycle; wraps this server's RTSP URL as a
  virtual ONVIF camera for UniFi Protect adoption (WS-Discovery + ONVIF
  Device/Media SOAP services returning the stream URI).
- **Zero-copy DMABUF/NVMM (#2)** — after on-device profiling shows the CPU hop
  is the bottleneck.
