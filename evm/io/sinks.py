"""Video output sinks behind a common protocol."""
import cv2


class FileSink:
    def __init__(self, path: str, fps: float, size: tuple[int, int]):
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
