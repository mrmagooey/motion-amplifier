"""Stdlib HTTP server dispatching ONVIF SOAP operations.

Single listener; dispatch is by the SOAP body's first child local-name
(path-independent, so both advertised service paths work). Responses echo the
request's SOAP version. Anonymous: recognized requests answer HTTP 200; any
wsse:Security header is ignored.
"""
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import soap
from .device import OnvifDevice

_DEVICE_OPS = {
    "GetDeviceInformation": soap.get_device_information,
    "GetCapabilities": soap.get_capabilities,
    "GetServices": soap.get_services,
    "GetScopes": soap.get_scopes,
}
_MEDIA_OPS = {
    "GetProfiles": soap.get_profiles,
    "GetStreamUri": soap.get_stream_uri,
    "GetVideoSources": soap.get_video_sources,
    "GetVideoEncoderConfigurations": soap.get_video_encoder_configurations,
}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # quiet

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        op, is_soap12 = soap.soap_operation(raw)
        dev = self.server.device

        if op == "GetSystemDateAndTime":
            body, status = soap.get_system_date_and_time(
                datetime.now(timezone.utc)), 200
        elif op in _DEVICE_OPS:
            body, status = _DEVICE_OPS[op](dev), 200
        elif op in _MEDIA_OPS:
            body, status = _MEDIA_OPS[op](dev), 200
        else:
            body, status = soap.soap_fault(f"unknown operation: {op}"), 500

        data = soap.wrap_envelope(body, soap12=is_soap12).encode("utf-8")
        ctype = "application/soap+xml" if is_soap12 else "text/xml"
        self.send_response(status)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class OnvifServer:
    def __init__(self, device: OnvifDevice, host: str = "0.0.0.0"):
        self.device = device
        self._httpd = ThreadingHTTPServer((host, device.http_port), _Handler)
        self._httpd.device = device
        self._thread = None

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    def start(self):
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        daemon=True)
        self._thread.start()

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
