"""GStreamer NVENC file sink (Jetson). gi/Gst imported lazily. The buffer-push
and EOS handling run only on-device and are verified via the on-device
checklist, not the x86 test suite."""
import numpy as np

from .gst_pipeline import build_encode_pipeline
from ._gst import load_gst as _load_gst

_TIMEOUT_NS = 5_000_000_000  # 5 s


class GstNvencFileSink:
    def __init__(self, path: str, fps: float, size: tuple,
                 codec: str = "h265", bitrate: int = 12000000):
        Gst = _load_gst()
        self._Gst = Gst
        self._pipeline = Gst.parse_launch(
            build_encode_pipeline(path, codec=codec, bitrate=bitrate))
        self._src = self._pipeline.get_by_name("src")
        if self._src is None:
            raise IOError("encode pipeline has no appsrc named 'src'")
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
        encode_error = None
        try:
            self._src.emit("end-of-stream")
            bus = self._pipeline.get_bus()
            msg = bus.timed_pop_filtered(
                _TIMEOUT_NS,
                self._Gst.MessageType.EOS | self._Gst.MessageType.ERROR)
            if msg is not None and msg.type == self._Gst.MessageType.ERROR:
                gerror, _debug = msg.parse_error()
                encode_error = IOError(
                    f"GStreamer NVENC encode error: {gerror.message}")
        finally:
            self._pipeline.set_state(self._Gst.State.NULL)
        if encode_error is not None:
            raise encode_error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
