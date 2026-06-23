"""Streamable temporal band-pass as the difference of two one-pole IIR
low-pass filters, applied per pyramid level against rolling state."""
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

    def process(self, pyr: list[np.ndarray]) -> list[np.ndarray]:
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
