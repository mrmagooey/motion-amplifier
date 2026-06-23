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


def test_backend_has_color_and_copy():
    import numpy as np
    from evm import backend
    bgr = np.random.rand(4, 4, 3).astype(np.float32)
    yiq = backend.bgr_to_yiq(bgr)
    back = backend.yiq_to_bgr(yiq)
    assert back.shape == bgr.shape
    assert np.allclose(back, bgr, atol=1e-5)
    c = backend.copy(bgr)
    c[0, 0, 0] += 1.0
    assert c[0, 0, 0] != bgr[0, 0, 0]  # copy is independent


def test_color_shim_matches_backend():
    import numpy as np
    from evm import backend, color
    bgr = np.random.rand(4, 4, 3).astype(np.float32)
    assert np.allclose(color.bgr_to_yiq(bgr), backend.bgr_to_yiq(bgr))
    assert np.allclose(color.yiq_to_bgr(bgr), backend.yiq_to_bgr(bgr))
