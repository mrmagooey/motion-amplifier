import numpy as np
from evm import color


def test_yiq_roundtrip():
    np.random.seed(0)
    bgr = np.random.rand(8, 8, 3).astype(np.float32)
    yiq = color.bgr_to_yiq(bgr)
    back = color.yiq_to_bgr(yiq)
    assert back.shape == bgr.shape
    assert np.allclose(back, bgr, atol=1e-5)


def test_known_pixel_yiq():
    # Pure-red BGR pixel: B=0, G=0, R=1. Standard NTSC RGB->YIQ:
    # Y≈0.299, I≈0.596, Q≈0.211. If R and B were swapped internally,
    # I would be ≈-0.322, so this test discriminates a channel-swap bug.
    red = np.array([[[0.0, 0.0, 1.0]]], dtype=np.float32)  # shape (1,1,3) BGR
    yiq = color.bgr_to_yiq(red)
    assert np.allclose(yiq[0, 0, 0], 0.299, atol=1e-3), f"Y={yiq[0,0,0]}"
    assert np.allclose(yiq[0, 0, 1], 0.596, atol=1e-3), f"I={yiq[0,0,1]}"
    assert np.allclose(yiq[0, 0, 2], 0.211, atol=1e-3), f"Q={yiq[0,0,2]}"


def test_grayscale_has_zero_chroma():
    gray = np.full((4, 4, 3), 0.5, dtype=np.float32)  # equal B=G=R
    yiq = color.bgr_to_yiq(gray)
    assert np.allclose(yiq[..., 1], 0.0, atol=1e-5)  # I
    assert np.allclose(yiq[..., 2], 0.0, atol=1e-5)  # Q
    assert np.allclose(yiq[..., 0], 0.5, atol=1e-5)  # Y
