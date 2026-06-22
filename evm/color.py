"""BGR<->YIQ conversion. OpenCV frames are BGR; EVM amplifies in YIQ."""
import numpy as np

# RGB -> YIQ
_RGB2YIQ = np.array([
    [0.299, 0.587, 0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523, 0.312],
], dtype=np.float32)
_YIQ2RGB = np.linalg.inv(_RGB2YIQ).astype(np.float32)


def bgr_to_yiq(bgr: np.ndarray) -> np.ndarray:
    rgb = bgr[..., ::-1]
    return rgb @ _RGB2YIQ.T


def yiq_to_bgr(yiq: np.ndarray) -> np.ndarray:
    rgb = yiq @ _YIQ2RGB.T
    return np.ascontiguousarray(rgb[..., ::-1])
