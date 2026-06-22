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
