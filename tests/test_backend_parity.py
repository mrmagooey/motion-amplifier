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


# --- FIX 4(a): Color conversion parity between numpy and torch backends ---

def test_bgr_to_yiq_parity():
    """Torch and numpy backends must agree on bgr_to_yiq within a tight bound.

    Measured max abs diff on a 64x64 random frame (seed=42): 0.00e+00.
    Threshold set at 1e-5 to catch any future regression while remaining
    above floating-point noise.
    """
    rng = np.random.default_rng(42)
    frame_u8 = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    frame_f32 = frame_u8.astype(np.float32) / 255.0

    b = TorchBackend(device="cpu")
    yiq_np = np_backend.bgr_to_yiq(frame_f32)
    yiq_t  = b.bgr_to_yiq(b.to_float(frame_u8)).numpy()

    max_diff = np.abs(yiq_np - yiq_t).max()
    assert max_diff < 1e-5, (
        f"bgr_to_yiq parity failed: max abs diff = {max_diff:.2e}"
    )


def test_yiq_to_bgr_parity():
    """Torch and numpy backends must agree on yiq_to_bgr within a tight bound.

    Measured max abs diff on a 64x64 random frame (seed=42): 1.79e-07.
    Threshold set at 1e-5, well above observed noise from float32 matmul order.
    """
    rng = np.random.default_rng(42)
    frame_u8 = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    frame_f32 = frame_u8.astype(np.float32) / 255.0

    b = TorchBackend(device="cpu")
    # Use numpy-path YIQ as shared input so the two calls only differ in the
    # yiq_to_bgr implementation, not in how YIQ was computed.
    yiq_np = np_backend.bgr_to_yiq(frame_f32)

    bgr_back_np = np_backend.yiq_to_bgr(yiq_np)
    bgr_back_t  = b.yiq_to_bgr(torch.from_numpy(yiq_np).float()).numpy()

    max_diff = np.abs(bgr_back_np - bgr_back_t).max()
    assert max_diff < 1e-5, (
        f"yiq_to_bgr parity failed: max abs diff = {max_diff:.2e}"
    )


# --- FIX 4(b): EVM full-pipeline output parity between numpy and torch ---

def test_evm_output_numpy_torch_parity():
    """Torch and numpy EVMProcessor must produce similar outputs on the same input.

    Any residual difference is expected and bounded: it arises because the
    numpy backend uses cv2.GaussianBlur (exact separable IIR-like filter) while
    the torch backend uses a depthwise conv2d with a replicate-padded 5x5
    Gaussian kernel.  This is not a bug; the mismatch is structurally bounded.

    Measured mean abs diff (uint8, post-settle) on 120-frame oscillating clip:
    0.4657.  Threshold set at 1.0 (~2x observed) to give headroom without being
    vacuous.
    """
    frames = _oscillating(120, 30.0, 0.5)
    cfg = EVMConfig(alpha=10.0)
    b_t = TorchBackend(device="cpu")

    proc_np = EVMProcessor(cfg, fps=30.0, frame_size=(64, 64),
                           backend=np_backend)
    proc_t  = EVMProcessor(cfg, fps=30.0, frame_size=(64, 64),
                           backend=b_t)

    outs_np = [proc_np.process(f) for f in frames]
    outs_t  = [proc_t.process(f)  for f in frames]

    settle = 10
    diffs = [
        np.abs(outs_np[i].astype(float) - outs_t[i].astype(float)).mean()
        for i in range(settle, len(frames))
    ]
    mean_diff = np.mean(diffs)
    # Threshold: ~2x the measured value of 0.4657 (uint8 pixel units).
    assert mean_diff < 1.0, (
        f"EVM numpy/torch output mean abs diff too large: {mean_diff:.4f} "
        f"(expected < 1.0; residual is from cv2 vs conv2d Gaussian kernel)"
    )
