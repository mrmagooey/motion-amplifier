from datetime import datetime, timezone
from evm.onvif import soap
from evm.onvif.device import OnvifDevice, PROFILE_TOKEN, VIDEO_SOURCE_TOKEN, VEC_TOKEN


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
    vs = soap.get_video_sources(d)
    assert "GetVideoSourcesResponse" in vs
    assert VIDEO_SOURCE_TOKEN in vs
    vec = soap.get_video_encoder_configurations(d)
    assert "GetVideoEncoderConfigurationsResponse" in vec
    assert VEC_TOKEN in vec and "H264" in vec


def test_stream_uri_with_ampersand_is_well_formed_xml():
    import xml.etree.ElementTree as ET
    d = OnvifDevice(stream_uri="rtsp://h:8554/evm?user=a&pass=b",
                    advertise_ip="1.2.3.4")
    env = soap.wrap_envelope(soap.get_stream_uri(d), soap12=True)
    ET.fromstring(env)            # must not raise (would raise pre-fix)
    assert "&amp;" in env          # the & was escaped


def test_device_information_with_ampersand_is_well_formed_xml():
    import xml.etree.ElementTree as ET
    d = OnvifDevice(stream_uri="rtsp://h:8554/evm", advertise_ip="1.2.3.4",
                    manufacturer="A&B")
    env = soap.wrap_envelope(soap.get_device_information(d), soap12=True)
    ET.fromstring(env)            # must not raise (would raise pre-fix)
    assert "&amp;" in env          # the & was escaped
