import numpy as np
from evm import backend


def test_reduce_halves_dimensions():
    img = np.random.rand(11, 13, 3).astype(np.float32)
    out = backend.reduce(img)
    assert out.shape == (6, 7, 3)  # (11+1)//2, (13+1)//2


def test_expand_matches_requested_size():
    img = np.random.rand(6, 7, 3).astype(np.float32)
    out = backend.expand(img, (11, 13))
    assert out.shape == (11, 13, 3)


def test_to_float_to_uint8_roundtrip():
    u = np.array([[0, 128, 255]], dtype=np.uint8)
    f = backend.to_float(u)
    assert f.dtype == np.float32 and 0.0 <= f.min() and f.max() <= 1.0
    back = backend.to_uint8(f)
    assert np.array_equal(back, u)


def test_to_uint8_clips_out_of_range():
    f = np.array([[-0.5, 0.5, 1.5]], dtype=np.float32)
    out = backend.to_uint8(f)
    assert out.min() == 0 and out.max() == 255
