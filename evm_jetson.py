"""Eulerian Video Magnification — Jetson (CUDA/NVENC) CLI.

VISUALIZATION TOOL, NOT A MEDICAL DEVICE. Do not use as a breathing monitor.

Decodes via NVDEC (GStreamer), runs EVM on the GPU (torch), encodes via NVENC
to a file. Requires a Jetson with CUDA + the L4T GStreamer plugins; on any
other machine it exits 4 (environment unavailable).
"""
import argparse
import sys

from evm.config import EVMConfig

_DISCLAIMER = ("This is a visualization tool, NOT a medical breathing monitor. "
               "Do not rely on it for clinical or safety purposes.")
_REQUIRED_ELEMENTS = ("nvv4l2decoder", "nvvidconv")


def build_parser():
    p = argparse.ArgumentParser(
        description="Eulerian Video Magnification (Jetson CUDA/NVENC).",
        epilog=_DISCLAIMER)
    p.add_argument("input", help="video file path or rtsp://|http:// URL")
    p.add_argument("output",
                   help="output: video file path (.mp4/.mkv) or "
                        "rtsp://[host][:port]/mount to serve an RTSP stream")
    p.add_argument("--low", type=float, default=0.2, dest="low_hz")
    p.add_argument("--high", type=float, default=1.0, dest="high_hz")
    p.add_argument("--alpha", type=float, default=20.0)
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--lambda-c", type=float, default=16.0, dest="lambda_c")
    p.add_argument("--fps", type=float, default=0.0, help="0 = infer from source")
    p.add_argument("--luma", action="store_true", dest="luma_only",
                   help="amplify luminance only")
    p.add_argument("--half", action="store_true", help="fp16 (CUDA only)")
    p.add_argument("--codec", choices=("h264", "h265"), default="h265",
                   help="output (NVENC) codec")
    p.add_argument("--input-codec", choices=("h264", "h265"), default="h264",
                   dest="input_codec",
                   help="RTSP input codec for depay/parse (ignored for files)")
    p.add_argument("--bitrate", type=int, default=12000000)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                   help="cpu is for off-device dry-runs only")
    return p


def check_environment(device, want_rtsp=False):
    """Return a list of missing requirements (empty == OK)."""
    missing = []
    try:
        import torch
        if device == "cuda" and not torch.cuda.is_available():
            missing.append("CUDA device")
    except ImportError:
        missing.append("torch")
    try:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        if not Gst.is_initialized():
            Gst.init(None)
        for el in _REQUIRED_ELEMENTS:
            if Gst.ElementFactory.find(el) is None:
                missing.append(f"GStreamer element {el}")
        if want_rtsp:
            try:
                gi.require_version("GstRtspServer", "1.0")
                from gi.repository import GstRtspServer  # noqa: F401
            except (ValueError, ImportError):
                missing.append("GStreamer RTSP server (gst-rtsp-server)")
    except Exception:
        missing.append("GStreamer (python3-gi + L4T plugins)")
    return missing


def wants_rtsp_output(output: str) -> bool:
    return output.startswith("rtsp://")


def _open_sink(output, fps, size, codec, bitrate):
    if wants_rtsp_output(output):
        from evm.io.gst_rtsp_sink import GstRtspServerSink, parse_rtsp_out_url
        port, mount = parse_rtsp_out_url(output)  # ValueError -> exit 2
        return GstRtspServerSink(mount, fps, size, codec=codec,
                                 bitrate=bitrate, port=port)
    from evm.io.gst_sinks import GstNvencFileSink
    return GstNvencFileSink(output, fps, size, codec=codec, bitrate=bitrate)


def _open_source(uri, input_codec):
    if uri.startswith(("rtsp://", "http://", "https://")):
        from evm.io.gst_sources import GstRtspSource
        return GstRtspSource(uri, codec=input_codec)
    from evm.io.gst_sources import GstFileSource
    return GstFileSource(uri)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    missing = check_environment(args.device,
                                want_rtsp=wants_rtsp_output(args.output))
    if missing:
        print("error: Jetson environment unavailable; missing: "
              + ", ".join(missing), file=sys.stderr)
        return 4

    config = EVMConfig(
        low_hz=args.low_hz, high_hz=args.high_hz, alpha=args.alpha,
        levels=args.levels, lambda_c=args.lambda_c, fps=args.fps,
        luma_only=args.luma_only)

    from evm.backends import get_backend
    from evm.pipeline import EVMProcessor

    try:
        source = _open_source(args.input, args.input_codec)
    except (IOError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    effective_fps = config.fps if config.fps > 0 else source.fps
    with source:
        try:
            config.validate(effective_fps)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        backend = get_backend("torch", device=args.device, half=args.half)
        processor = EVMProcessor(config, fps=effective_fps,
                                 frame_size=source.size, backend=backend)
        try:
            sink = _open_sink(args.output, effective_fps, source.size,
                              args.codec, args.bitrate)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        except (IOError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
        try:
            with sink:
                while True:
                    frame = source.read()
                    if frame is None:
                        break
                    sink.write(processor.process(frame))
        except (IOError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
    print(_DISCLAIMER, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
