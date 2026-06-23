"""Pure GStreamer launch-string builders for the Jetson NVDEC/NVENC pipelines.

Kept free of any gi/Gst import so they are unit-testable on any machine. The
element names target JetPack 6.x (L4T r36): nvv4l2decoder / nvv4l2h26{4,5}enc /
nvvidconv.
"""

_DECODE_TAIL = (
    "nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink name=sink emit-signals=true max-buffers=2 drop=false"
)


def build_decode_pipeline(uri: str, *, is_rtsp: bool, codec: str = "h264",
                          latency: int = 200) -> str:
    if is_rtsp:
        if codec == "h265":
            depay = "rtph265depay ! h265parse"
        else:
            depay = "rtph264depay ! h264parse"
        return (f"rtspsrc location={uri} latency={latency} ! {depay} ! "
                f"{_DECODE_TAIL}")
    return f"filesrc location={uri} ! parsebin ! {_DECODE_TAIL}"


def build_encode_pipeline(path: str, *, codec: str = "h265",
                          bitrate: int = 12000000) -> str:
    if codec == "h265":
        enc, parse = "nvv4l2h265enc", "h265parse"
    else:
        enc, parse = "nvv4l2h264enc", "h264parse"
    mux = "qtmux" if path.endswith(".mp4") else "matroskamux"
    return (
        "appsrc name=src is-live=true format=time ! "
        "videoconvert ! nvvidconv ! "
        f"{enc} bitrate={bitrate} ! {parse} ! {mux} ! "
        f"filesink location={path}"
    )
