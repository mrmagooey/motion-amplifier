import numpy as np
import pytest


def _gst_ok():
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        if not Gst.is_initialized():
            Gst.init(None)
        return Gst.ElementFactory.find("nvv4l2h265enc") is not None
    except Exception:
        return False


def _cuda_ok():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not (_gst_ok() and _cuda_ok()),
                    reason="requires Jetson CUDA + NVENC (device only)")
def test_nvenc_roundtrip(tmp_path):
    """On-device: encode magnified frames via NVENC, confirm a playable file."""
    from evm.io.gst_sinks import GstNvencFileSink
    out = str(tmp_path / "dev_out.mp4")
    h, w, fps, n = 240, 320, 30.0, 30
    with GstNvencFileSink(out, fps, (h, w), codec="h265") as sink:
        for _ in range(n):
            sink.write(np.full((h, w, 3), 120, dtype=np.uint8))
    import os
    assert os.path.getsize(out) > 0
