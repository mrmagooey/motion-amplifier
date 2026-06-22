import numpy as np
from evm import color


def test_yiq_roundtrip():
    bgr = np.random.rand(8, 8, 3).astype(np.float32)
    yiq = color.bgr_to_yiq(bgr)
    back = color.yiq_to_bgr(yiq)
    assert back.shape == bgr.shape
    assert np.allclose(back, bgr, atol=1e-5)


def test_grayscale_has_zero_chroma():
    gray = np.full((4, 4, 3), 0.5, dtype=np.float32)  # equal B=G=R
    yiq = color.bgr_to_yiq(gray)
    assert np.allclose(yiq[..., 1], 0.0, atol=1e-5)  # I
    assert np.allclose(yiq[..., 2], 0.0, atol=1e-5)  # Q
    assert np.allclose(yiq[..., 0], 0.5, atol=1e-5)  # Y
