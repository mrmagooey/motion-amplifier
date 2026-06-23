import numpy as np
import pytest


def _rtsp_ready():
    try:
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstRtspServer", "1.0")
        from gi.repository import Gst, GstRtspServer  # noqa: F401
        if not Gst.is_initialized():
            Gst.init(None)
        return Gst.ElementFactory.find("nvv4l2h265enc") is not None
    except Exception:
        return False


@pytest.mark.skipif(not _rtsp_ready(),
                    reason="requires Jetson GStreamer + NVENC + GstRtspServer")
def test_rtsp_sink_starts_and_accepts_writes():
    """On-device: the sink starts a server and accepts writes without error
    (full client-pull verification is in the on-device checklist)."""
    from evm.io.gst_rtsp_sink import GstRtspServerSink
    with GstRtspServerSink("evmtest", 30.0, (64, 64), codec="h265",
                           port=18554) as sink:
        for _ in range(10):
            sink.write(np.full((64, 64, 3), 120, dtype=np.uint8))  # dropped pre-client
