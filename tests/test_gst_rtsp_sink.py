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


def test_parse_rtsp_out_url_with_port():
    from evm.io.gst_rtsp_sink import parse_rtsp_out_url
    assert parse_rtsp_out_url("rtsp://0.0.0.0:9000/cam") == (9000, "cam")


def test_parse_rtsp_out_url_default_port():
    from evm.io.gst_rtsp_sink import parse_rtsp_out_url
    assert parse_rtsp_out_url("rtsp://host/evm") == (8554, "evm")


def test_parse_rtsp_out_url_rejects_non_rtsp():
    from evm.io.gst_rtsp_sink import parse_rtsp_out_url
    with pytest.raises(ValueError):
        parse_rtsp_out_url("http://host/evm")


def test_parse_rtsp_out_url_rejects_empty_mount():
    from evm.io.gst_rtsp_sink import parse_rtsp_out_url
    with pytest.raises(ValueError):
        parse_rtsp_out_url("rtsp://host/")


def test_gst_rtsp_sink_module_imports_without_gi():
    import importlib
    m = importlib.import_module("evm.io.gst_rtsp_sink")
    assert hasattr(m, "GstRtspServerSink")
    assert hasattr(m, "parse_rtsp_out_url")


def test_gst_rtsp_sink_construction_without_gi_raises():
    from evm.io.gst_rtsp_sink import GstRtspServerSink
    try:
        import gi  # noqa: F401
        has_gi = True
    except Exception:
        has_gi = False
    if has_gi:
        pytest.skip("gi present; construction path is device-specific")
    with pytest.raises((ImportError, ValueError, OSError)):
        GstRtspServerSink("evm", 30.0, (64, 64))
