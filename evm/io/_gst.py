"""Shared lazy GStreamer loader. gi is NOT imported at module top-level so this
module can be imported safely on non-Jetson (x86) machines."""


def load_gst():
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    if not Gst.is_initialized():
        Gst.init(None)
    return Gst
