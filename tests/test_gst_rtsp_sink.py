from evm.io.gst_pipeline import build_rtsp_factory_launch
import pytest


def test_factory_launch_h265():
    s = build_rtsp_factory_launch(codec="h265", bitrate=8000000)
    assert s.startswith("(") and s.endswith(")")
    assert "appsrc name=src" in s and "is-live=true" in s
    assert "nvv4l2h265enc" in s and "bitrate=8000000" in s
    assert "rtph265pay name=pay0" in s and "pt=96" in s


def test_factory_launch_h264_default_bitrate():
    s = build_rtsp_factory_launch(codec="h264")
    assert "nvv4l2h264enc" in s and "rtph264pay name=pay0" in s
    assert "bitrate=12000000" in s


def test_factory_launch_rejects_unknown_codec():
    with pytest.raises(ValueError):
        build_rtsp_factory_launch(codec="av1")
