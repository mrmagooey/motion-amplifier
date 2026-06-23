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
