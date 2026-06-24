"""WS-Discovery: respond to ONVIF Probe with a ProbeMatch.

The ProbeMatch builder is pure; the responder binds a UDP socket, attempts to
join the WS-Discovery multicast group (failing gracefully so manual-add still
works), and unicasts a ProbeMatch back to each Probe sender.
"""
import socket
import threading
import uuid
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

from .device import OnvifDevice

WSD_GROUP = "239.255.255.250"
WSD_PORT = 3702


def build_probe_match(device: OnvifDevice, relates_to: str) -> str:
    msg_id = "urn:uuid:" + str(uuid.uuid4())
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
        'xmlns:a="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
        'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" '
        'xmlns:dn="http://www.onvif.org/ver10/network/wsdl" '
        'xmlns:tds="http://www.onvif.org/ver10/device/wsdl">'
        '<s:Header>'
        f'<a:MessageID>{msg_id}</a:MessageID>'
        f'<a:RelatesTo>{escape(relates_to)}</a:RelatesTo>'
        '<a:To>http://schemas.xmlsoap.org/ws/2004/08/addressing/role/anonymous</a:To>'
        '<a:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/ProbeMatches</a:Action>'
        '</s:Header><s:Body><d:ProbeMatches><d:ProbeMatch>'
        '<a:EndpointReference><a:Address>'
        f'urn:uuid:{escape(device.serial)}</a:Address></a:EndpointReference>'
        '<d:Types>dn:NetworkVideoTransmitter tds:Device</d:Types>'
        '<d:Scopes>onvif://www.onvif.org/Profile/Streaming '
        'onvif://www.onvif.org/type/video_encoder</d:Scopes>'
        f'<d:XAddrs>{escape(device.xaddr("device"))}</d:XAddrs>'
        '<d:MetadataVersion>1</d:MetadataVersion>'
        '</d:ProbeMatch></d:ProbeMatches></s:Body></s:Envelope>'
    )


def parse_probe_message_id(data: bytes):
    """Return the MessageID of a WS-Discovery Probe, or None if not a Probe."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return None
    body = next((c for c in root if c.tag.split("}")[-1] == "Body"), None)
    if body is None or not any(c.tag.split("}")[-1] == "Probe" for c in body):
        return None
    header = next((c for c in root if c.tag.split("}")[-1] == "Header"), None)
    if header is None:
        return None
    mid = next((e for e in header if e.tag.split("}")[-1] == "MessageID"), None)
    return (mid.text or "").strip() if mid is not None else None


class WSDiscoveryResponder:
    def __init__(self, device: OnvifDevice, bind_ip: str = "0.0.0.0",
                 port: int = WSD_PORT):
        self.device = device
        self.bind_ip = bind_ip
        self._port = port
        self._sock = None
        self._thread = None
        self._running = False

    @property
    def port(self) -> int:
        return self._port

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.bind_ip, self._port))
        self._port = self._sock.getsockname()[1]
        try:
            mreq = socket.inet_aton(WSD_GROUP) + socket.inet_aton("0.0.0.0")
            self._sock.setsockopt(socket.IPPROTO_IP,
                                  socket.IP_ADD_MEMBERSHIP, mreq)
        except OSError:
            pass  # multicast join failed -> still serve unicast / manual-add
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            try:
                data, addr = self._sock.recvfrom(65535)
            except OSError:
                break
            mid = parse_probe_message_id(data)
            if mid is not None:
                reply = build_probe_match(self.device, mid).encode("utf-8")
                try:
                    self._sock.sendto(reply, addr)
                except OSError:
                    pass

    def stop(self):
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
