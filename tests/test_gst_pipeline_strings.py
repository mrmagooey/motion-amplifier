import pytest
from evm.io.gst_pipeline import build_decode_pipeline, build_encode_pipeline


def test_decode_file():
    s = build_decode_pipeline("/x.mp4", is_rtsp=False)
    assert "filesrc location=/x.mp4" in s
    assert "parsebin" in s and "nvv4l2decoder" in s
    assert "format=BGR" in s and "appsink" in s
    assert "rtspsrc" not in s


def test_decode_rtsp_h264():
    s = build_decode_pipeline("rtsp://cam/s", is_rtsp=True, codec="h264", latency=100)
    assert "rtspsrc location=rtsp://cam/s latency=100" in s
    assert "rtph264depay" in s and "h264parse" in s
    assert "nvv4l2decoder" in s and "appsink" in s


def test_decode_rtsp_h265():
    s = build_decode_pipeline("rtsp://cam/s", is_rtsp=True, codec="h265")
    assert "rtph265depay" in s and "h265parse" in s


def test_encode_h265_mp4():
    s = build_encode_pipeline("/out.mp4", codec="h265", bitrate=8000000)
    assert "appsrc" in s and "nvv4l2h265enc" in s and "h265parse" in s
    assert "bitrate=8000000" in s and "qtmux" in s
    assert "filesink location=/out.mp4" in s


def test_encode_h264_mkv_default_bitrate():
    s = build_encode_pipeline("/out.mkv", codec="h264")
    assert "nvv4l2h264enc" in s and "h264parse" in s
    assert "matroskamux" in s and "bitrate=12000000" in s


# --- FIX 1: metacharacter injection guard tests ---

def test_decode_raises_on_space_in_uri():
    """A URI with whitespace must be rejected to prevent pipeline injection."""
    with pytest.raises(ValueError, match="GStreamer-launch metacharacters"):
        build_decode_pipeline("/tmp/my out.mp4", is_rtsp=False)


def test_encode_raises_on_bang_in_path():
    """A path containing '!' would inject a GStreamer element separator."""
    with pytest.raises(ValueError, match="GStreamer-launch metacharacters"):
        build_encode_pipeline("/tmp/out!file.mp4", codec="h265")


def test_decode_rtsp_url_with_query_string_allowed():
    """RTSP URLs with query strings (?, &, =) must pass through without error."""
    s = build_decode_pipeline("rtsp://cam/s?profile=high", is_rtsp=True,
                              codec="h264")
    assert "rtsp://cam/s?profile=high" in s


def test_decode_raises_on_comma_in_uri():
    """A comma in the URI would break GStreamer caps syntax."""
    with pytest.raises(ValueError, match="GStreamer-launch metacharacters"):
        build_decode_pipeline("/tmp/a,b.mp4", is_rtsp=False)


# --- MINOR: unsupported codec validation ---

def test_encode_raises_on_unsupported_codec():
    """Unsupported codecs must raise ValueError, not silently default."""
    with pytest.raises(ValueError, match="unsupported codec"):
        build_encode_pipeline("/out.mp4", codec="av1")


def test_decode_raises_on_unsupported_codec():
    """Unsupported codecs on decode side must also raise ValueError."""
    with pytest.raises(ValueError, match="unsupported codec"):
        build_decode_pipeline("rtsp://cam/s", is_rtsp=True, codec="vp9")
