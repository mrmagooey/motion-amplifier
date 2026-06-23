import numpy as np
import pytest

torch = pytest.importorskip("torch")
from evm.backend_torch import TorchBackend


def _be():
    return TorchBackend(device="cpu", half=False)


def test_to_float_to_uint8_roundtrip():
    b = _be()
    u = np.array([[[0, 128, 255]]], dtype=np.uint8)
    f = b.to_float(u)
    assert f.dtype == torch.float32
    back = b.to_uint8(f)
    assert isinstance(back, np.ndarray) and back.dtype == np.uint8
    assert np.array_equal(back, u)


def test_reduce_halves_dimensions():
    b = _be()
    img = b.to_float((np.random.rand(11, 13, 3) * 255).astype(np.uint8))
    out = b.reduce(img)
    assert tuple(out.shape) == (6, 7, 3)


def test_expand_matches_requested_size():
    b = _be()
    img = b.to_float((np.random.rand(6, 7, 3) * 255).astype(np.uint8))
    out = b.expand(img, (11, 13))
    assert tuple(out.shape) == (11, 13, 3)


def test_known_pixel_yiq():
    b = _be()
    red = b.to_float(np.array([[[0, 0, 255]]], dtype=np.uint8))  # BGR red
    yiq = b.bgr_to_yiq(red)
    assert abs(float(yiq[0, 0, 0]) - 0.299) < 1e-2  # Y
    assert abs(float(yiq[0, 0, 1]) - 0.596) < 1e-2  # I
    assert abs(float(yiq[0, 0, 2]) - 0.211) < 1e-2  # Q


def test_yiq_roundtrip_and_copy():
    b = _be()
    bgr = b.to_float((np.random.rand(8, 8, 3) * 255).astype(np.uint8))
    back = b.yiq_to_bgr(b.bgr_to_yiq(bgr))
    assert torch.allclose(back, bgr, atol=1e-3)
    c = b.copy(bgr)
    c[0, 0, 0] += 1.0
    assert float(c[0, 0, 0]) != float(bgr[0, 0, 0])
