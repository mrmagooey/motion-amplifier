"""Numpy implementation of the array-ops seam.

Every numeric primitive the EVM algorithm needs lives here. The pyramid,
filter, and pipeline modules call only these functions, so a future torch
backend can re-implement this interface without touching the algorithm.
"""
import cv2
import numpy as np

_KSIZE = (5, 5)


def to_float(img_uint8: np.ndarray) -> np.ndarray:
    return img_uint8.astype(np.float32) / 255.0


def to_uint8(img_float: np.ndarray) -> np.ndarray:
    return np.clip(img_float * 255.0, 0, 255).astype(np.uint8)


def zeros_like(img: np.ndarray) -> np.ndarray:
    return np.zeros_like(img)


def reduce(img: np.ndarray) -> np.ndarray:
    """Gaussian blur, then downsample to ((H+1)//2, (W+1)//2)."""
    h, w = img.shape[:2]
    blurred = cv2.GaussianBlur(img, _KSIZE, 0)
    dst = cv2.resize(blurred, ((w + 1) // 2, (h + 1) // 2),
                     interpolation=cv2.INTER_LINEAR)
    return dst.astype(np.float32)


def expand(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Upsample to exact size=(H, W), then Gaussian blur."""
    h, w = size
    up = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.GaussianBlur(up, _KSIZE, 0)
    return out.astype(np.float32)


# --- color (moved from color.py so the seam is complete for a torch swap) ---
_RGB2YIQ = np.array([
    [0.299, 0.587, 0.114],
    [0.596, -0.274, -0.322],
    [0.211, -0.523, 0.312],
], dtype=np.float32)
_YIQ2RGB = np.linalg.inv(_RGB2YIQ).astype(np.float32)


def bgr_to_yiq(bgr: np.ndarray) -> np.ndarray:
    return bgr[..., ::-1] @ _RGB2YIQ.T


def yiq_to_bgr(yiq: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray((yiq @ _YIQ2RGB.T)[..., ::-1])


def copy(img: np.ndarray) -> np.ndarray:
    return img.copy()
