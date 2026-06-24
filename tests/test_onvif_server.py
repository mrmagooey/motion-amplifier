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
