"""Eulerian Video Magnification — CPU reference CLI.

VISUALIZATION TOOL, NOT A MEDICAL DEVICE. Do not use as a breathing monitor.
"""
import argparse
import sys

import cv2

from evm.config import EVMConfig
from evm.io.sinks import FileSink
from evm.io.sources import open_source
from evm.pipeline import EVMProcessor

_DISCLAIMER = ("This is a visualization tool, NOT a medical breathing monitor. "
               "Do not rely on it for clinical or safety purposes.")


def build_parser():
    p = argparse.ArgumentParser(
        description="Eulerian Video Magnification (CPU reference).",
        epilog=_DISCLAIMER)
    p.add_argument("input", help="video file path or rtsp://|http:// URL")
    p.add_argument("output", help="output video file path (.mp4)")
    p.add_argument("--low", type=float, default=0.2, dest="low_hz")
    p.add_argument("--high", type=float, default=1.0, dest="high_hz")
    p.add_argument("--alpha", type=float, default=20.0)
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--lambda-c", type=float, default=16.0, dest="lambda_c")
    p.add_argument("--fps", type=float, default=0.0,
                   help="0 = infer from source")
    p.add_argument("--luma", action="store_true", dest="luma_only",
                   help="amplify luminance only")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    config = EVMConfig(
        low_hz=args.low_hz, high_hz=args.high_hz, alpha=args.alpha,
        levels=args.levels, lambda_c=args.lambda_c, fps=args.fps,
        luma_only=args.luma_only)
    try:
        source = open_source(args.input)
    except IOError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    with source:
        effective_fps = config.fps if config.fps > 0 else source.fps
        try:
            config.validate(effective_fps)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

        processor = EVMProcessor(config, fps=effective_fps, frame_size=source.size)
        try:
            with FileSink(args.output, effective_fps, source.size) as sink:
                while True:
                    frame = source.read()
                    if frame is None:
                        break
                    sink.write(processor.process(frame))
        except (IOError, cv2.error) as e:
            print(f"error: {e}", file=sys.stderr)
            return 3
    print(_DISCLAIMER, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
