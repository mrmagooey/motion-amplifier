"""Pure GStreamer launch-string builders for the Jetson NVDEC/NVENC pipelines.

Kept free of any gi/Gst import so they are unit-testable on any machine. The
element names target JetPack 6.x (L4T r36): nvv4l2decoder / nvv4l2h26{4,5}enc /
nvvidconv.
"""
import re

_DECODE_TAIL = (
    "nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink name=sink emit-signals=true max-buffers=2 drop=false"
)

_UNSAFE_RE = re.compile(r'[\s!,]')

_SUPPORTED_CODECS = ("h264", "h265")


def _reject_unsafe(value: str) -> None:
    """Raise ValueError if *value* contains GStreamer-launch metacharacters.

    Whitespace, ``!`` (pipeline separator), and ``,`` (caps separator) are
    rejected.  ``=``, ``:``, ``/``, ``?``, ``&``, and ``@`` are allowed
    because RTSP URLs legitimately use them.
    """
    if _UNSAFE_RE.search(value):
        raise ValueError(
            f"location contains GStreamer-launch metacharacters: {value!r}"
        )


def build_decode_pipeline(uri: str, *, is_rtsp: bool, codec: str = "h264",
                          latency: int = 200) -> str:
    _reject_unsafe(uri)
    if codec not in _SUPPORTED_CODECS:
        raise ValueError(f"unsupported codec: {codec!r}")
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
    _reject_unsafe(path)
    if codec not in _SUPPORTED_CODECS:
        raise ValueError(f"unsupported codec: {codec!r}")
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


def build_rtsp_factory_launch(*, codec: str = "h265",
                              bitrate: int = 12000000) -> str:
    """Launch string for a GstRtspServer media factory: appsrc -> NVENC ->
    RTP payloader. Wrapped in ( ) as the factory requires; appsrc is named
    'src' and the payloader 'pay0' (the RTSP server's required pad name)."""
    if codec not in _SUPPORTED_CODECS:
        raise ValueError(f"unsupported codec: {codec!r}")
    if codec == "h265":
        enc, pay = "nvv4l2h265enc", "rtph265pay"
    else:
        enc, pay = "nvv4l2h264enc", "rtph264pay"
    return (
        "( appsrc name=src is-live=true format=time ! "
        "videoconvert ! nvvidconv ! "
        f"{enc} bitrate={bitrate} ! {pay} name=pay0 pt=96 )"
    )
