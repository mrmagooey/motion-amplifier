import importlib


def test_gst_modules_import_without_gi():
    # Lazy gi import means these modules import fine on a machine without
    # GStreamer; only construction needs gi.
    src = importlib.import_module("evm.io.gst_sources")
    snk = importlib.import_module("evm.io.gst_sinks")
    assert hasattr(src, "GstFileSource")
    assert hasattr(src, "GstRtspSource")
    assert hasattr(snk, "GstNvencFileSink")


def test_construction_without_gstreamer_raises_clearly():
    import pytest
    from evm.io.gst_sources import GstFileSource
    try:
        import gi  # noqa: F401
        has_gi = True
    except Exception:
        has_gi = False
    if has_gi:
        pytest.skip("gi present; construction error path is device-specific")
    with pytest.raises((ImportError, OSError)):
        GstFileSource("/nonexistent.mp4")
