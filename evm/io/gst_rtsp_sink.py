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
            loop = self._GLib.MainLoop.new(ctx, False)
            with self._lock:
                self._loop = loop
            loop.run()
        finally:
            ctx.pop_thread_default()

    def _on_media_configure(self, factory, media):
        appsrc = media.get_element().get_by_name("src")  # "src" must match the appsrc name in build_rtsp_factory_launch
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
                return  # no client connected yet -> drop (real-time stream)
            pts = self._pts
            self._pts += self._duration
        data = np.ascontiguousarray(frame, dtype=np.uint8).tobytes()
        buf = self._Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)
        buf.pts = pts
        buf.duration = self._duration  # set once in __init__, immutable -> safe outside lock
        if appsrc.emit("push-buffer", buf) != self._Gst.FlowReturn.OK:
            with self._lock:
                if self._appsrc is appsrc:
                    self._appsrc = None  # client gone -> drop until reconnect

    def release(self):
        try:
            with self._lock:
                loop = self._loop
            if loop is not None:
                loop.quit()
            if self._thread.is_alive():
                self._thread.join(timeout=_JOIN_TIMEOUT_S)
        finally:
            with self._lock:
                self._appsrc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
