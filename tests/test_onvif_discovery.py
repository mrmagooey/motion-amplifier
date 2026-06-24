import socket
import time

from evm.onvif.device import OnvifDevice
from evm.onvif import discovery


def _dev():
    return OnvifDevice(stream_uri="rtsp://10.0.0.5:8554/evm",
                       advertise_ip="10.0.0.9", http_port=8000, serial="sn-42")


_PROBE = (
    '<?xml version="1.0"?>'
    '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
    'xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
    'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">'
    '<s:Header><a:MessageID>urn:uuid:probe-123</a:MessageID>'
    '<a:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</a:Action>'
    '</s:Header><s:Body><d:Probe/></s:Body></s:Envelope>'
).encode("utf-8")


def test_build_probe_match_echoes_message_id_and_xaddr():
    s = discovery.build_probe_match(_dev(), "urn:uuid:probe-123")
    assert "<a:RelatesTo>urn:uuid:probe-123</a:RelatesTo>" in s
    assert "NetworkVideoTransmitter" in s
    assert "http://10.0.0.9:8000/onvif/device_service" in s


def test_parse_probe_message_id():
    assert discovery.parse_probe_message_id(_PROBE) == "urn:uuid:probe-123"
    assert discovery.parse_probe_message_id(b"garbage") is None
    not_probe = _PROBE.replace(b"<d:Probe/>", b"<d:Hello/>")
    assert discovery.parse_probe_message_id(not_probe) is None


def test_responder_round_trip_localhost():
    resp = discovery.WSDiscoveryResponder(_dev(), bind_ip="127.0.0.1", port=0)
    resp.start()
    try:
        cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cli.settimeout(3.0)
        cli.sendto(_PROBE, ("127.0.0.1", resp.port))
        data, _ = cli.recvfrom(65535)
        cli.close()
        assert b"ProbeMatches" in data
        assert b"urn:uuid:probe-123" in data  # echoed RelatesTo
    finally:
        resp.stop()


def test_probe_match_escapes_message_id():
    import xml.etree.ElementTree as ET
    s = discovery.build_probe_match(_dev(), "urn:uuid:a&b<c")
    ET.fromstring(s)            # must not raise (would raise pre-fix)
    assert "&amp;" in s and "&lt;" in s
