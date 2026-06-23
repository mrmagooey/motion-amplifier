"""GStreamer NVDEC sources (Jetson). gi/Gst imported lazily so importing this
module on a non-Jetson machine is harmless; only construction needs gi.

The caps-negotiation and buffer-mapping code runs only on-device and is
verified via the on-device checklist, not the x86 test suite.
"""
import numpy as np

from .gst_pipeline import build_decode_pipeline
from ._gst import load_gst as _load_gst

_TIMEOUT_NS = 5_000_000_000  # 5 s


class _GstSource:
    def __init__(self, launch: str):
        Gst = _load_gst()
        self._Gst = Gst
        self._pipeline = Gst.parse_launch(launch)
        self._sink = self._pipeline.get_by_name("sink")
        if self._sink is None:
            raise IOError("decode pipeline has no appsink named 'sink'")
        if self._pipeline.set_state(Gst.State.PLAYING) == \
                Gst.StateChangeReturn.FAILURE:
            raise IOError("GStreamer decode pipeline failed to start")
        try:
            self.fps, self.size = self._negotiate()
        except Exception:
            self._pipeline.set_state(Gst.State.NULL)
            raise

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
