"""Virtual ONVIF camera — advertise an RTSP stream for UniFi Protect adoption.

VISUALIZATION TOOL, NOT A MEDICAL DEVICE. Do not use as a breathing monitor.

Runs an ONVIF device server (WS-Discovery + Device/Media SOAP) that points
Protect at the given --stream-uri (the RTSP stream served by evm_jetson.py).
Pure Python; runs anywhere, not just the Jetson.
"""
import argparse
import signal
import sys
import threading

from evm.onvif.device import OnvifDevice
from evm.onvif.discovery import WSDiscoveryResponder
from evm.onvif.net import detect_lan_ip
from evm.onvif.server import OnvifServer

_DISCLAIMER = ("This is a visualization tool, NOT a medical breathing monitor. "
               "Do not rely on it for clinical or safety purposes.")


def build_parser():
    p = argparse.ArgumentParser(
        description="Virtual ONVIF camera advertising an RTSP stream.",
        epilog=_DISCLAIMER)
    p.add_argument("--stream-uri", required=True, dest="stream_uri",
                   help="RTSP URL to advertise (e.g. rtsp://<ip>:8554/evm)")
    p.add_argument("--port", type=int, default=8000,
                   help="HTTP port for the ONVIF SOAP services")
    p.add_argument("--advertise-ip", default=None, dest="advertise_ip",
                   help="IP to embed in XAddrs (default: auto-detected LAN IP)")
    p.add_argument("--manufacturer", default="MotionAmplifier")
    p.add_argument("--model", default="EVM-Virtual")
    p.add_argument("--serial", default="evm-0001")
    p.add_argument("--name", default="EVM Magnified")
    p.add_argument("--no-discovery", action="store_true", dest="no_discovery",
                   help="serve HTTP only (no WS-Discovery multicast responder)")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    ip = args.advertise_ip or detect_lan_ip()
    device = OnvifDevice(
        stream_uri=args.stream_uri, advertise_ip=ip, http_port=args.port,
        manufacturer=args.manufacturer, model=args.model, serial=args.serial,
        name=args.name)

    try:
        server = OnvifServer(device, host="0.0.0.0")
        server.start()
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3

    responder = None
    if not args.no_discovery:
        responder = WSDiscoveryResponder(device)
        try:
            responder.start()
        except OSError as e:
            print(f"warning: WS-Discovery unavailable ({e}); "
                  f"serving HTTP only (add the camera by IP in Protect)",
                  file=sys.stderr)
            responder = None

    print(f"ONVIF device at {device.xaddr('device')} advertising "
          f"{device.stream_uri}", file=sys.stderr)
    print(_DISCLAIMER, file=sys.stderr)

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *a: stop.set())
    signal.signal(signal.SIGINT, lambda *a: stop.set())
    try:
        stop.wait()
    finally:
        if responder is not None:
            responder.stop()
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
