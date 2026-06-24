# ONVIF Virtual Camera Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A standalone, stdlib-only ONVIF *device* server that advertises a given RTSP stream URL as a virtual ONVIF camera (WS-Discovery + Device/Media SOAP), so UniFi Protect can discover, adopt, and pull the magnified stream.

**Architecture:** Pure-Python package `evm/onvif/`: an `OnvifDevice` config + shared tokens, pure SOAP/XML response builders, a WS-Discovery ProbeMatch builder + UDP responder, and a stdlib-HTTP SOAP dispatcher (single listener, dispatch by SOAP body op local-name, respond in the request's SOAP version). A `onvif_server.py` CLI runs it pointing at an `--stream-uri`. No GStreamer/CUDA — fully testable on x86 (localhost HTTP + UDP).

**Tech Stack:** Python 3.12 stdlib only (`http.server`, `socketserver`, `socket`, `xml.etree.ElementTree`, `urllib`, `uuid`, `datetime`, `threading`, `signal`).

## Global Constraints

- **Stdlib only** — no new pip/apt dependencies (x86 or Jetson).
- Decoupled from the magnifier: a standalone CLI taking `--stream-uri rtsp://…`; does not touch the GPU loop.
- Shared tokens are load-bearing and MUST be consistent: `PROFILE_TOKEN="evm0"`, `VIDEO_SOURCE_TOKEN="vs0"`, `VSC_TOKEN="vsc0"`, `VEC_TOKEN="vec0"`. `GetProfiles` advertises `PROFILE_TOKEN`; `GetStreamUri` returns the stream URI (single-profile device).
- XAddrs: `http://<advertise_ip>:<http_port>/onvif/<service>_service` for service in {`device`,`media`}.
- Single HTTP listener; the handler dispatches by the SOAP **body's first child local-name** (path-independent — both advertised paths work). Response echoes the request SOAP version: SOAP 1.1 → `text/xml` + `http://schemas.xmlsoap.org/soap/envelope/`; SOAP 1.2 → `application/soap+xml` + `http://www.w3.org/2003/05/soap-envelope`.
- Anonymous: every recognized request → HTTP 200 + valid SOAP; any `wsse:Security` header is ignored (no auth in v1). Unknown op / unparseable → SOAP Fault, HTTP 500.
- `GetStreamUri` MediaUri MUST include `InvalidAfterConnect=false`, `InvalidAfterReboot=false`, `Timeout=PT0S`.
- WS-Discovery ProbeMatch MUST echo the Probe's `MessageID` in `RelatesTo` and include Types `dn:NetworkVideoTransmitter tds:Device` and the device XAddr.
- `detect_lan_ip()` uses the UDP connect-trick (not hostname resolution); falls back to `127.0.0.1`.
- Visualization-tool-not-medical disclaimer in the CLI epilog + on startup.
- TDD; run tests via `.venv/bin/python -m pytest …` from the project root. Full suite currently 72 passed + 2 skipped — regression gate (these tests add to it).

---

## File Structure

- `evm/onvif/__init__.py` — package marker.
- `evm/onvif/device.py` — `OnvifDevice` dataclass + shared token constants + `xaddr()`.
- `evm/onvif/net.py` — `detect_lan_ip()`.
- `evm/onvif/soap.py` — `wrap_envelope`, `soap_operation` parser, `soap_fault`, and per-op builders.
- `evm/onvif/discovery.py` — `build_probe_match`, `parse_probe_message_id`, `WSDiscoveryResponder`.
- `evm/onvif/server.py` — `OnvifServer` + request handler (dispatch table).
- `onvif_server.py` — CLI entry.
- `tests/test_onvif_device.py`, `test_onvif_net.py`, `test_onvif_soap.py`, `test_onvif_discovery.py`, `test_onvif_server.py`, `test_onvif_cli.py`.
- `README.md` — ONVIF section + on-device/Protect checklist.

---

### Task 1: Config (`OnvifDevice` + tokens) and LAN-IP detection

**Files:**
- Create: `evm/onvif/__init__.py`, `evm/onvif/device.py`, `evm/onvif/net.py`
- Test: `tests/test_onvif_device.py`, `tests/test_onvif_net.py`

**Interfaces:**
- Produces:
  - `device.OnvifDevice(stream_uri, advertise_ip, http_port=8000, manufacturer="MotionAmplifier", model="EVM-Virtual", firmware="1.0", serial="evm-0001", hardware_id="evm-hw-1", name="EVM Magnified")` dataclass with `xaddr(service: str) -> str`.
  - `device.PROFILE_TOKEN`, `VIDEO_SOURCE_TOKEN`, `VSC_TOKEN`, `VEC_TOKEN` (str constants).
  - `net.detect_lan_ip() -> str`.

- [ ] **Step 1: Write the failing tests**

`tests/test_onvif_device.py`:
```python
from evm.onvif.device import OnvifDevice, PROFILE_TOKEN


def test_xaddr_builds_service_urls():
    d = OnvifDevice(stream_uri="rtsp://10.0.0.5:8554/evm",
                    advertise_ip="10.0.0.9", http_port=8000)
    assert d.xaddr("device") == "http://10.0.0.9:8000/onvif/device_service"
    assert d.xaddr("media") == "http://10.0.0.9:8000/onvif/media_service"


def test_defaults_and_tokens():
    d = OnvifDevice(stream_uri="rtsp://x/y", advertise_ip="1.2.3.4")
    assert d.http_port == 8000 and d.manufacturer == "MotionAmplifier"
    assert PROFILE_TOKEN == "evm0"
```

`tests/test_onvif_net.py`:
```python
import re
from evm.onvif.net import detect_lan_ip


def test_detect_lan_ip_returns_ipv4():
    ip = detect_lan_ip()
    assert re.match(r"^\d{1,3}(\.\d{1,3}){3}$", ip), ip
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_onvif_device.py tests/test_onvif_net.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.onvif'`.

- [ ] **Step 3: Create the modules**

`evm/onvif/__init__.py`:
```python
"""Virtual ONVIF camera: advertise an RTSP stream for UniFi Protect adoption.

Pure-Python (stdlib only); no GStreamer/CUDA. See
docs/superpowers/specs/2026-06-24-onvif-virtual-camera-design.md.
"""
```

`evm/onvif/device.py`:
```python
"""ONVIF device configuration and shared tokens.

The tokens are load-bearing: GetProfiles advertises PROFILE_TOKEN and the
configurations reference the other tokens; they must stay consistent across
the SOAP builders.
"""
from dataclasses import dataclass

PROFILE_TOKEN = "evm0"
VIDEO_SOURCE_TOKEN = "vs0"
VSC_TOKEN = "vsc0"
VEC_TOKEN = "vec0"


@dataclass
class OnvifDevice:
    stream_uri: str
    advertise_ip: str
    http_port: int = 8000
    manufacturer: str = "MotionAmplifier"
    model: str = "EVM-Virtual"
    firmware: str = "1.0"
    serial: str = "evm-0001"
    hardware_id: str = "evm-hw-1"
    name: str = "EVM Magnified"

    def xaddr(self, service: str) -> str:
        return (f"http://{self.advertise_ip}:{self.http_port}"
                f"/onvif/{service}_service")
```

`evm/onvif/net.py`:
```python
"""LAN IP detection via the UDP connect-trick (reliable on multi-homed hosts;
no packet is actually sent)."""
import socket


def detect_lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_onvif_device.py tests/test_onvif_net.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add evm/onvif/__init__.py evm/onvif/device.py evm/onvif/net.py tests/test_onvif_device.py tests/test_onvif_net.py
git commit -m "feat: ONVIF OnvifDevice config + tokens + LAN-IP detection"
```

---

### Task 2: SOAP response builders + envelope + operation parser

**Files:**
- Create: `evm/onvif/soap.py`
- Test: `tests/test_onvif_soap.py`

**Interfaces:**
- Consumes: `evm.onvif.device` (`OnvifDevice`, tokens).
- Produces (all return inner-body XML strings unless noted):
  - `wrap_envelope(body_xml: str, *, soap12: bool=True) -> str`
  - `soap_operation(request_xml: bytes) -> tuple[str | None, bool]` — `(op_local_name, is_soap12)`; op None if unparseable / no body child.
  - `soap_fault(reason: str) -> str`
  - Device: `get_system_date_and_time(now)`, `get_device_information(dev)`, `get_capabilities(dev)`, `get_services(dev)`, `get_scopes(dev)`
  - Media: `get_profiles(dev)`, `get_stream_uri(dev)`, `get_video_sources(dev)`, `get_video_encoder_configurations(dev)`

- [ ] **Step 1: Write the failing tests** (`tests/test_onvif_soap.py`)

```python
from datetime import datetime, timezone
from evm.onvif import soap
from evm.onvif.device import OnvifDevice, PROFILE_TOKEN


def _dev():
    return OnvifDevice(stream_uri="rtsp://10.0.0.5:8554/evm",
                       advertise_ip="10.0.0.9", http_port=8000,
                       manufacturer="ACME", serial="sn-42")


def test_wrap_envelope_soap12_vs_11():
    s12 = soap.wrap_envelope("<x/>", soap12=True)
    assert "http://www.w3.org/2003/05/soap-envelope" in s12
    s11 = soap.wrap_envelope("<x/>", soap12=False)
    assert "http://schemas.xmlsoap.org/soap/envelope/" in s11


def test_soap_operation_extracts_local_name_both_versions():
    body12 = (b'<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
              b'<s:Body><GetDeviceInformation '
              b'xmlns="http://www.onvif.org/ver10/device/wsdl"/></s:Body></s:Envelope>')
    assert soap.soap_operation(body12) == ("GetDeviceInformation", True)
    body11 = (b'<s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/">'
              b'<s:Body><GetProfiles '
              b'xmlns="http://www.onvif.org/ver10/media/wsdl"/></s:Body></s:Envelope>')
    assert soap.soap_operation(body11) == ("GetProfiles", False)


def test_soap_operation_handles_garbage():
    assert soap.soap_operation(b"not xml")[0] is None


def test_device_information_has_identity():
    s = soap.get_device_information(_dev())
    assert "ACME" in s and "sn-42" in s and "GetDeviceInformationResponse" in s


def test_capabilities_advertises_media_xaddr():
    s = soap.get_capabilities(_dev())
    assert "http://10.0.0.9:8000/onvif/media_service" in s


def test_profiles_contains_profile_token():
    s = soap.get_profiles(_dev())
    assert PROFILE_TOKEN in s and "GetProfilesResponse" in s


def test_stream_uri_has_uri_and_flags():
    s = soap.get_stream_uri(_dev())
    assert "rtsp://10.0.0.5:8554/evm" in s
    assert "<tt:InvalidAfterConnect>false</tt:InvalidAfterConnect>" in s
    assert "<tt:InvalidAfterReboot>false</tt:InvalidAfterReboot>" in s


def test_system_date_and_time_renders():
    s = soap.get_system_date_and_time(datetime(2026, 6, 24, 12, 30, 5,
                                                tzinfo=timezone.utc))
    assert "<tt:Year>2026</tt:Year>" in s and "GetSystemDateAndTimeResponse" in s


def test_video_sources_and_encoder_configs():
    d = _dev()
    assert "GetVideoSourcesResponse" in soap.get_video_sources(d)
    assert "GetVideoEncoderConfigurationsResponse" in soap.get_video_encoder_configurations(d)
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_onvif_soap.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.onvif.soap'`.

- [ ] **Step 3: Create `evm/onvif/soap.py`**

```python
"""Pure SOAP/XML builders for the minimal ONVIF Profile-S adoption set.

Each builder returns the inner <...Response> body XML; the dispatcher wraps it
in the request's SOAP version via wrap_envelope. No sockets, no I/O.
"""
import xml.etree.ElementTree as ET

from .device import (OnvifDevice, PROFILE_TOKEN, VIDEO_SOURCE_TOKEN,
                     VSC_TOKEN, VEC_TOKEN)

SOAP11_NS = "http://schemas.xmlsoap.org/soap/envelope/"
SOAP12_NS = "http://www.w3.org/2003/05/soap-envelope"


def wrap_envelope(body_xml: str, *, soap12: bool = True) -> str:
    ns = SOAP12_NS if soap12 else SOAP11_NS
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<s:Envelope xmlns:s="{ns}" '
        'xmlns:tds="http://www.onvif.org/ver10/device/wsdl" '
        'xmlns:trt="http://www.onvif.org/ver10/media/wsdl" '
        'xmlns:tt="http://www.onvif.org/ver10/schema">'
        f'<s:Body>{body_xml}</s:Body></s:Envelope>'
    )


def soap_operation(request_xml: bytes):
    """Return (operation_local_name | None, is_soap12)."""
    try:
        root = ET.fromstring(request_xml)
    except ET.ParseError:
        return None, True
    is_soap12 = root.tag.startswith("{" + SOAP12_NS + "}")
    body = next((c for c in root if c.tag.split("}")[-1] == "Body"), None)
    if body is None or len(body) == 0:
        return None, is_soap12
    return list(body)[0].tag.split("}")[-1], is_soap12


def soap_fault(reason: str) -> str:
    return (
        '<s:Fault><s:Code><s:Value>s:Receiver</s:Value></s:Code>'
        f'<s:Reason><s:Text xml:lang="en">{reason}</s:Text></s:Reason></s:Fault>'
    )


def get_system_date_and_time(now) -> str:
    return (
        '<tds:GetSystemDateAndTimeResponse><tds:SystemDateAndTime>'
        '<tt:DateTimeType>NTP</tt:DateTimeType>'
        '<tt:DaylightSavings>false</tt:DaylightSavings>'
        '<tt:TimeZone><tt:TZ>UTC0</tt:TZ></tt:TimeZone>'
        '<tt:UTCDateTime>'
        f'<tt:Time><tt:Hour>{now.hour}</tt:Hour>'
        f'<tt:Minute>{now.minute}</tt:Minute>'
        f'<tt:Second>{now.second}</tt:Second></tt:Time>'
        f'<tt:Date><tt:Year>{now.year}</tt:Year>'
        f'<tt:Month>{now.month}</tt:Month><tt:Day>{now.day}</tt:Day></tt:Date>'
        '</tt:UTCDateTime>'
        '</tds:SystemDateAndTime></tds:GetSystemDateAndTimeResponse>'
    )


def get_device_information(dev: OnvifDevice) -> str:
    return (
        '<tds:GetDeviceInformationResponse>'
        f'<tds:Manufacturer>{dev.manufacturer}</tds:Manufacturer>'
        f'<tds:Model>{dev.model}</tds:Model>'
        f'<tds:FirmwareVersion>{dev.firmware}</tds:FirmwareVersion>'
        f'<tds:SerialNumber>{dev.serial}</tds:SerialNumber>'
        f'<tds:HardwareId>{dev.hardware_id}</tds:HardwareId>'
        '</tds:GetDeviceInformationResponse>'
    )


def get_capabilities(dev: OnvifDevice) -> str:
    return (
        '<tds:GetCapabilitiesResponse><tds:Capabilities>'
        f'<tt:Device><tt:XAddr>{dev.xaddr("device")}</tt:XAddr></tt:Device>'
        f'<tt:Media><tt:XAddr>{dev.xaddr("media")}</tt:XAddr>'
        '<tt:StreamingCapabilities>'
        '<tt:RTPMulticast>false</tt:RTPMulticast>'
        '<tt:RTP_TCP>true</tt:RTP_TCP>'
        '<tt:RTP_RTSP_TCP>true</tt:RTP_RTSP_TCP>'
        '</tt:StreamingCapabilities></tt:Media>'
        '</tds:Capabilities></tds:GetCapabilitiesResponse>'
    )


def get_services(dev: OnvifDevice) -> str:
    def svc(ns, service):
        return (f'<tds:Service><tds:Namespace>{ns}</tds:Namespace>'
                f'<tds:XAddr>{dev.xaddr(service)}</tds:XAddr>'
                '<tds:Version><tt:Major>2</tt:Major><tt:Minor>60</tt:Minor>'
                '</tds:Version></tds:Service>')
    return (
        '<tds:GetServicesResponse>'
        + svc("http://www.onvif.org/ver10/device/wsdl", "device")
        + svc("http://www.onvif.org/ver10/media/wsdl", "media")
        + '</tds:GetServicesResponse>'
    )


def get_scopes(dev: OnvifDevice) -> str:
    scopes = [
        "onvif://www.onvif.org/type/video_encoder",
        "onvif://www.onvif.org/Profile/Streaming",
        f"onvif://www.onvif.org/name/{dev.name.replace(' ', '_')}",
        f"onvif://www.onvif.org/hardware/{dev.model}",
    ]
    items = "".join(
        '<tds:Scopes><tt:ScopeDef>Fixed</tt:ScopeDef>'
        f'<tt:ScopeItem>{s}</tt:ScopeItem></tds:Scopes>' for s in scopes)
    return f'<tds:GetScopesResponse>{items}</tds:GetScopesResponse>'


def _vsc_xml() -> str:
    return (
        f'<tt:VideoSourceConfiguration token="{VSC_TOKEN}">'
        '<tt:Name>vsc0</tt:Name><tt:UseCount>1</tt:UseCount>'
        f'<tt:SourceToken>{VIDEO_SOURCE_TOKEN}</tt:SourceToken>'
        '<tt:Bounds x="0" y="0" width="1920" height="1080"/>'
        '</tt:VideoSourceConfiguration>'
    )


def _vec_xml() -> str:
    return (
        f'<tt:VideoEncoderConfiguration token="{VEC_TOKEN}">'
        '<tt:Name>vec0</tt:Name><tt:UseCount>1</tt:UseCount>'
        '<tt:Encoding>H264</tt:Encoding>'
        '<tt:Resolution><tt:Width>1920</tt:Width><tt:Height>1080</tt:Height>'
        '</tt:Resolution><tt:Quality>5</tt:Quality>'
        '<tt:RateControl><tt:FrameRateLimit>30</tt:FrameRateLimit>'
        '<tt:EncodingInterval>1</tt:EncodingInterval>'
        '<tt:BitrateLimit>12000</tt:BitrateLimit></tt:RateControl>'
        '<tt:H264><tt:GovLength>30</tt:GovLength>'
        '<tt:H264Profile>Main</tt:H264Profile></tt:H264>'
        '</tt:VideoEncoderConfiguration>'
    )


def get_profiles(dev: OnvifDevice) -> str:
    return (
        '<trt:GetProfilesResponse>'
        f'<trt:Profiles token="{PROFILE_TOKEN}" fixed="true">'
        f'<tt:Name>{dev.name}</tt:Name>'
        f'{_vsc_xml()}{_vec_xml()}'
        '</trt:Profiles></trt:GetProfilesResponse>'
    )


def get_stream_uri(dev: OnvifDevice) -> str:
    return (
        '<trt:GetStreamUriResponse><trt:MediaUri>'
        f'<tt:Uri>{dev.stream_uri}</tt:Uri>'
        '<tt:InvalidAfterConnect>false</tt:InvalidAfterConnect>'
        '<tt:InvalidAfterReboot>false</tt:InvalidAfterReboot>'
        '<tt:Timeout>PT0S</tt:Timeout>'
        '</trt:MediaUri></trt:GetStreamUriResponse>'
    )


def get_video_sources(dev: OnvifDevice) -> str:
    return (
        '<trt:GetVideoSourcesResponse>'
        f'<trt:VideoSources token="{VIDEO_SOURCE_TOKEN}">'
        '<tt:Framerate>30</tt:Framerate>'
        '<tt:Resolution><tt:Width>1920</tt:Width><tt:Height>1080</tt:Height>'
        '</tt:Resolution></trt:VideoSources>'
        '</trt:GetVideoSourcesResponse>'
    )


def get_video_encoder_configurations(dev: OnvifDevice) -> str:
    return (
        '<trt:GetVideoEncoderConfigurationsResponse>'
        f'{_vec_xml()}'
        '</trt:GetVideoEncoderConfigurationsResponse>'
    )
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_onvif_soap.py -v`
Expected: PASS (9 tests).

- [ ] **Step 5: Commit**

```bash
git add evm/onvif/soap.py tests/test_onvif_soap.py
git commit -m "feat: ONVIF SOAP builders, envelope wrapper, operation parser"
```

---

### Task 3: WS-Discovery (ProbeMatch builder + responder)

**Files:**
- Create: `evm/onvif/discovery.py`
- Test: `tests/test_onvif_discovery.py`

**Interfaces:**
- Consumes: `evm.onvif.device.OnvifDevice`.
- Produces:
  - `build_probe_match(device, relates_to: str) -> str` — full WS-Discovery SOAP envelope.
  - `parse_probe_message_id(data: bytes) -> str | None` — the `MessageID` of a `Probe`, else None.
  - `WSDiscoveryResponder(device, bind_ip="0.0.0.0", port=3702)` with `start()`, `stop()`, `port` property.

- [ ] **Step 1: Write the failing tests** (`tests/test_onvif_discovery.py`)

```python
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
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_onvif_discovery.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.onvif.discovery'`.

- [ ] **Step 3: Create `evm/onvif/discovery.py`**

```python
"""WS-Discovery: respond to ONVIF Probe with a ProbeMatch.

The ProbeMatch builder is pure; the responder binds a UDP socket, attempts to
join the WS-Discovery multicast group (failing gracefully so manual-add still
works), and unicasts a ProbeMatch back to each Probe sender.
"""
import socket
import threading
import uuid
import xml.etree.ElementTree as ET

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
        f'<a:RelatesTo>{relates_to}</a:RelatesTo>'
        '<a:To>http://schemas.xmlsoap.org/ws/2004/08/addressing/role/anonymous</a:To>'
        '<a:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/ProbeMatches</a:Action>'
        '</s:Header><s:Body><d:ProbeMatches><d:ProbeMatch>'
        '<a:EndpointReference><a:Address>'
        f'urn:uuid:{device.serial}</a:Address></a:EndpointReference>'
        '<d:Types>dn:NetworkVideoTransmitter tds:Device</d:Types>'
        '<d:Scopes>onvif://www.onvif.org/Profile/Streaming '
        'onvif://www.onvif.org/type/video_encoder</d:Scopes>'
        f'<d:XAddrs>{device.xaddr("device")}</d:XAddrs>'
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
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_onvif_discovery.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add evm/onvif/discovery.py tests/test_onvif_discovery.py
git commit -m "feat: ONVIF WS-Discovery ProbeMatch builder + UDP responder"
```

---

### Task 4: HTTP SOAP server + integration tests

**Files:**
- Create: `evm/onvif/server.py`
- Test: `tests/test_onvif_server.py`

**Interfaces:**
- Consumes: `evm.onvif.device.OnvifDevice`, `evm.onvif.soap`.
- Produces:
  - `OnvifServer(device, host="0.0.0.0")` with `start()`, `stop()`, `port` property, context manager.
  - Handler dispatches by SOAP body op local-name; `GetSystemDateAndTime` → current UTC; device/media ops → their builders; unknown → SOAP Fault + HTTP 500. Response echoes request SOAP version.

- [ ] **Step 1: Write the failing tests** (`tests/test_onvif_server.py`)

```python
import urllib.request
import urllib.error

from evm.onvif.device import OnvifDevice
from evm.onvif.server import OnvifServer

_DEV_NS = "http://www.onvif.org/ver10/device/wsdl"
_MEDIA_NS = "http://www.onvif.org/ver10/media/wsdl"


def _dev():
    return OnvifDevice(stream_uri="rtsp://10.0.0.5:8554/evm",
                       advertise_ip="127.0.0.1", http_port=0,
                       manufacturer="ACME", serial="sn-42")


def _envelope(op, ns, *, soap12=True):
    env_ns = ("http://www.w3.org/2003/05/soap-envelope" if soap12
              else "http://schemas.xmlsoap.org/soap/envelope/")
    return (f'<s:Envelope xmlns:s="{env_ns}">'
            f'<s:Body><{op} xmlns="{ns}"/></s:Body></s:Envelope>').encode()


def _post(port, op, ns, *, soap12=True, path="device_service"):
    ctype = ("application/soap+xml" if soap12 else "text/xml")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/onvif/{path}",
        data=_envelope(op, ns, soap12=soap12),
        headers={"Content-Type": ctype}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_get_device_information_over_http():
    with OnvifServer(_dev(), host="127.0.0.1") as srv:
        status, body = _post(srv.port, "GetDeviceInformation", _DEV_NS)
    assert status == 200 and "ACME" in body and "sn-42" in body


def test_get_system_date_and_time_over_http():
    with OnvifServer(_dev(), host="127.0.0.1") as srv:
        status, body = _post(srv.port, "GetSystemDateAndTime", _DEV_NS)
    assert status == 200 and "GetSystemDateAndTimeResponse" in body


def test_profile_token_round_trip_to_stream_uri():
    with OnvifServer(_dev(), host="127.0.0.1") as srv:
        s1, profiles = _post(srv.port, "GetProfiles", _MEDIA_NS, path="media_service")
        assert s1 == 200 and 'token="evm0"' in profiles
        s2, uri = _post(srv.port, "GetStreamUri", _MEDIA_NS, path="media_service")
    assert s2 == 200 and "rtsp://10.0.0.5:8554/evm" in uri


def test_soap11_request_gets_soap11_response():
    with OnvifServer(_dev(), host="127.0.0.1") as srv:
        status, body = _post(srv.port, "GetDeviceInformation", _DEV_NS, soap12=False)
    assert status == 200
    assert "http://schemas.xmlsoap.org/soap/envelope/" in body


def test_unknown_operation_returns_fault_500():
    with OnvifServer(_dev(), host="127.0.0.1") as srv:
        status, body = _post(srv.port, "GetPtzConfigurations", _DEV_NS)
    assert status == 500 and "Fault" in body
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_onvif_server.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'evm.onvif.server'`.

- [ ] **Step 3: Create `evm/onvif/server.py`**

```python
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
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_onvif_server.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Run the full suite (regression)**

Run: `.venv/bin/python -m pytest -q`
Expected: all prior pass + new (was 72 passed, 2 skipped).

- [ ] **Step 6: Commit**

```bash
git add evm/onvif/server.py tests/test_onvif_server.py
git commit -m "feat: ONVIF HTTP SOAP server with op dispatch + integration tests"
```

---

### Task 5: CLI `onvif_server.py` + e2e + README

**Files:**
- Create: `onvif_server.py`
- Test: `tests/test_onvif_cli.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `evm.onvif.net.detect_lan_ip`, `evm.onvif.device.OnvifDevice`, `evm.onvif.server.OnvifServer`, `evm.onvif.discovery.WSDiscoveryResponder`.
- Produces: CLI `onvif_server.py --stream-uri rtsp://… [--port N] [--advertise-ip IP] [--no-discovery] [identity flags]`; exit 0 on clean shutdown, 2 on bad args (argparse), 3 on HTTP bind failure.

- [ ] **Step 1: Write the failing test** (`tests/test_onvif_cli.py`)

```python
import subprocess
import sys
import time
import socket
import pathlib
import urllib.request


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_cli_serves_stream_uri_then_shuts_down():
    script = str(pathlib.Path(__file__).resolve().parent.parent / "onvif_server.py")
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, script, "--stream-uri", "rtsp://10.0.0.5:8554/evm",
         "--port", str(port), "--advertise-ip", "127.0.0.1", "--no-discovery"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        env = ('<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
               '<s:Body><GetStreamUri '
               'xmlns="http://www.onvif.org/ver10/media/wsdl"/></s:Body></s:Envelope>')
        body = None
        for _ in range(50):  # wait up to ~5s for the server to come up
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/onvif/media_service",
                    data=env.encode(),
                    headers={"Content-Type": "application/soap+xml"}, method="POST")
                with urllib.request.urlopen(req, timeout=1) as r:
                    body = r.read().decode()
                break
            except Exception:
                time.sleep(0.1)
        assert body is not None and "rtsp://10.0.0.5:8554/evm" in body
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    assert proc.returncode == 0


def test_cli_requires_stream_uri():
    script = str(pathlib.Path(__file__).resolve().parent.parent / "onvif_server.py")
    r = subprocess.run([sys.executable, script], capture_output=True, text=True)
    assert r.returncode == 2  # argparse usage error
```

- [ ] **Step 2: Run to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_onvif_cli.py -v`
Expected: FAIL — `onvif_server.py` does not exist.

- [ ] **Step 3: Create `onvif_server.py`**

```python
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
        responder.start()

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
```

- [ ] **Step 4: Run the CLI test + full suite**

Run: `.venv/bin/python -m pytest tests/test_onvif_cli.py -v`
Expected: PASS (2 tests).
Run: `.venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 5: Append an ONVIF section to `README.md`**

```markdown
## ONVIF virtual camera (ingest into UniFi Protect)

UniFi Protect ingests third-party feeds via ONVIF, not raw RTSP. `onvif_server.py`
advertises the magnified RTSP stream as a virtual ONVIF camera so Protect can
discover and adopt it. It is pure Python (stdlib only) and runs anywhere — on
the Jetson alongside the magnifier, or any host that can reach the stream.

> Still a visualization tool, NOT a medical breathing monitor.

### Usage

Run the magnifier serving RTSP, then the ONVIF server advertising that URL:

```bash
# 1) magnifier serves RTSP (on the Jetson)
python3 evm_jetson.py rtsp://CAMERA rtsp://0.0.0.0:8554/evm --codec h265
# 2) ONVIF server advertises it (two processes)
python3 onvif_server.py --stream-uri rtsp://<jetson-ip>:8554/evm --port 8000
```

Flags: `--stream-uri` (required), `--port` (default 8000), `--advertise-ip`
(default auto-detected LAN IP), `--manufacturer/--model/--serial/--name`,
`--no-discovery` (HTTP only; add the camera by IP in Protect instead of
auto-discovery). Exit codes: 0 clean shutdown (SIGINT/SIGTERM); 2 bad args;
3 HTTP port bind failure.

### On-device / Protect verification checklist

The SOAP server and discovery are unit/integration-tested on localhost, but
real Protect adoption can only be verified on the LAN:

1. Start both processes; in Protect, add a camera — the virtual device should
   appear via auto-discovery (or add it by `<advertise-ip>` if discovery is
   blocked on the network).
2. **#1 risk — auth:** if Protect prompts for credentials, enter anything; the
   v1 server ignores auth and answers anonymously (HTTP 200). If Protect
   *requires* valid ONVIF credentials, adoption fails → WS-UsernameToken auth
   must be added (documented as deferred).
3. After adoption, confirm Protect plays the magnified stream (it calls
   GetProfiles then GetStreamUri to learn the RTSP URL).
4. On a multi-homed Jetson, verify `--advertise-ip` is the interface Protect
   reaches (auto-detect uses the default route).
```

- [ ] **Step 6: Run the full suite once more**

Run: `.venv/bin/python -m pytest -q`
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add onvif_server.py tests/test_onvif_cli.py README.md
git commit -m "feat: onvif_server CLI + e2e test + README ONVIF section"
```

---

## Notes for the implementer

- Run every `pytest` from the project root with `.venv/bin/python -m pytest` so `evm` imports.
- This component is **stdlib-only and fully runnable on x86** — there is no "device-only" code here except real UniFi Protect adoption (a manual checklist). Do not gate any test behind hardware.
- The profile-token round-trip (`GetProfiles` advertises `PROFILE_TOKEN`, `GetStreamUri` returns the stream URI) is the load-bearing adoption path — `test_profile_token_round_trip_to_stream_uri` is the key test; do not weaken it.
- Keep the SOAP builders pure (no sockets). Only `server.py`/`discovery.py` touch the network.
- WS-Discovery binds UDP 3702 in production; tests use an ephemeral port + unicast Probe, so they need no multicast and no privileges.
