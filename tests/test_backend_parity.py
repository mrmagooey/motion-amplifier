import numpy as np
import pytest

torch = pytest.importorskip("torch")
from evm import backend as np_backend
from evm.backend_torch import TorchBackend
from evm.backends import get_backend
from evm.config import EVMConfig
from evm.pipeline import EVMProcessor
from evm import pyramid


def test_get_backend_dispatch():
    assert get_backend("numpy") is np_backend
    assert isinstance(get_backend("torch", device="cpu"), TorchBackend)
    with pytest.raises(ValueError):
        get_backend("bogus")


def test_torch_pyramid_reconstruct_identity():
    b = TorchBackend(device="cpu")
    img = b.to_float((np.random.rand(64, 48, 3) * 255).astype(np.uint8))
    pyr = pyramid.build_laplacian(img, 4, backend=b)
    out = pyramid.reconstruct(pyr, backend=b)
    assert torch.allclose(out, img, atol=1e-3)  # telescoping sum -> exact


def test_alpha0_torch_preserves_image():
    b = TorchBackend(device="cpu")
    proc = EVMProcessor(EVMConfig(alpha=0.0), fps=30.0, frame_size=(64, 64),
                        backend=b)
    frame = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    out = proc.process(frame)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - frame.astype(int)).mean() < 2.0


def _oscillating(n, fps, freq, h=64, w=64):
    frames = []
    for i in range(n):
        f = np.full((h, w, 3), 128, dtype=np.float32)
        f[20:40, 20:40, :] += 4.0 * np.sin(2 * np.pi * freq * i / fps)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


def test_torch_backend_amplifies_in_band_motion():
    b = TorchBackend(device="cpu")
    frames = _oscillating(300, 30.0, 0.5)
    proc = EVMProcessor(EVMConfig(alpha=30.0), fps=30.0, frame_size=(64, 64),
                        backend=b)
    outs = [proc.process(f) for f in frames]
    s = 150
    pin = np.array([float(f[20:40, 20:40, 1].mean()) for f in frames[s:]])
    pout = np.array([float(o[20:40, 20:40, 1].mean()) for o in outs[s:]])
    assert pout.std() > 1.5 * pin.std()
