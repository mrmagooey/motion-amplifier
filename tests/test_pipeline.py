# tests/test_pipeline.py
import numpy as np
from evm.config import EVMConfig
from evm.pipeline import EVMProcessor


def _oscillating_clip(n, fps, freq, h=64, w=64):
    """Static gray background with a low-contrast patch whose brightness
    oscillates at `freq` Hz. Returns list of uint8 BGR frames."""
    frames = []
    for i in range(n):
        f = np.full((h, w, 3), 128, dtype=np.float32)
        delta = 4.0 * np.sin(2 * np.pi * freq * i / fps)  # +/-4 levels, subtle
        f[20:40, 20:40, :] += delta
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


def test_output_shape_and_dtype_preserved():
    proc = EVMProcessor(EVMConfig(), fps=30.0, frame_size=(64, 64))
    out = proc.process(np.full((64, 64, 3), 100, dtype=np.uint8))
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8


def test_in_band_motion_is_amplified():
    fps, n, freq = 30.0, 300, 0.5
    frames = _oscillating_clip(n, fps, freq)
    proc = EVMProcessor(EVMConfig(alpha=30.0), fps=fps, frame_size=(64, 64))
    outs = [proc.process(f) for f in frames]
    settle = 150
    patch_in = np.array([float(f[20:40, 20:40, 1].mean()) for f in frames[settle:]])
    patch_out = np.array([float(o[20:40, 20:40, 1].mean()) for o in outs[settle:]])
    # amplified output should swing wider than the input patch
    assert patch_out.std() > 1.5 * patch_in.std()


def test_static_region_far_less_affected_than_patch():
    fps, n, freq = 30.0, 200, 0.5
    frames = _oscillating_clip(n, fps, freq)
    proc = EVMProcessor(EVMConfig(alpha=30.0), fps=fps, frame_size=(64, 64))
    outs = [proc.process(f) for f in frames]
    settle = 150
    # corner is far from the moving patch; blur may leak a little, so compare
    # relatively: the static corner must vary far less than the moving patch.
    corner = np.array([float(o[0:8, 0:8, 1].mean()) for o in outs[settle:]])
    patch = np.array([float(o[20:40, 20:40, 1].mean()) for o in outs[settle:]])
    assert corner.std() * 5 < patch.std()


def test_levels_clamped_for_tiny_frame():
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        EVMProcessor(EVMConfig(levels=10), fps=30.0, frame_size=(16, 16))
        assert any("levels" in str(x.message).lower() for x in w)


def test_processor_accepts_backend_kwarg():
    import numpy as np
    from evm import backend
    proc = EVMProcessor(EVMConfig(), fps=30.0, frame_size=(64, 64), backend=backend)
    out = proc.process(np.full((64, 64, 3), 100, dtype=np.uint8))
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
