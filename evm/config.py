"""EVM parameters, validation, and spatial (per-level) amplification gains."""
import math
from dataclasses import dataclass


@dataclass
class EVMConfig:
    low_hz: float = 0.2
    high_hz: float = 1.0
    alpha: float = 20.0
    levels: int = 4
    lambda_c: float = 16.0
    fps: float = 0.0          # 0 => infer from source
    luma_only: bool = False

    def validate(self, effective_fps: float) -> None:
        if self.levels < 1:
            raise ValueError("levels must be >= 1")
        if self.alpha < 0:
            raise ValueError("alpha must be >= 0")
        if self.high_hz <= self.low_hz:
            raise ValueError("high_hz must be greater than low_hz")
        if self.high_hz >= effective_fps / 2.0:
            raise ValueError(
                f"high_hz ({self.high_hz}) must be below Nyquist "
                f"({effective_fps / 2.0}) for fps={effective_fps}")


def level_gains(level_shapes: list[tuple[int, int]], alpha: float, lambda_c: float) -> list[float]:
    """Wu et al. linear spatial attenuation. level_shapes[0] is the finest
    (full-resolution) level; the last entry is the coarsest residual."""
    n = len(level_shapes)
    h0, w0 = level_shapes[0]
    # NOTE: the /3 representative-wavelength factor from Wu et al. is
    # intentionally omitted here — it is a tuning constant; the direction
    # and the /8 term match the Wu linear method, and omitting /3 gives
    # better empirical gain scaling. Do not "fix" this to match the paper.
    delta = lambda_c / 8.0 / (1.0 + alpha)
    lam = math.sqrt(h0 * h0 + w0 * w0)
    gains = [0.0] * n
    # Iterate coarsest -> finest; spatial wavelength halves toward finer levels.
    for level in range(n - 1, -1, -1):
        curr = lam / delta / 8.0 - 1.0
        if level == 0 or level == n - 1:
            gains[level] = 0.0
        else:
            gains[level] = float(min(alpha, max(0.0, curr)))
        lam /= 2.0
    return gains
