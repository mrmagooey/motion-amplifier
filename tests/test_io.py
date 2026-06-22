import numpy as np
from evm.io.sources import FileSource, RtspSource, open_source
from evm.io.sinks import FileSink


def test_open_source_dispatch(monkeypatch):
    import evm.io.sources as s
    import cv2

    class FakeCap:
        def isOpened(self): return True
        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS: return 30.0
            if prop == cv2.CAP_PROP_FRAME_WIDTH: return 320.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT: return 240.0
            return 0.0
        def read(self): return False, None
        def release(self): pass

    monkeypatch.setattr(s.cv2, "VideoCapture", lambda *a, **k: FakeCap())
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
