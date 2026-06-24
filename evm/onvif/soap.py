"""Pure SOAP/XML builders for the minimal ONVIF Profile-S adoption set.

Each builder returns the inner <...Response> body XML; the dispatcher wraps it
in the request's SOAP version via wrap_envelope. No sockets, no I/O.
"""
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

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
        return None, True  # unparseable: version unknowable; default to SOAP 1.2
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
        f'<tds:Manufacturer>{escape(dev.manufacturer)}</tds:Manufacturer>'
        f'<tds:Model>{escape(dev.model)}</tds:Model>'
        f'<tds:FirmwareVersion>{escape(dev.firmware)}</tds:FirmwareVersion>'
        f'<tds:SerialNumber>{escape(dev.serial)}</tds:SerialNumber>'
        f'<tds:HardwareId>{escape(dev.hardware_id)}</tds:HardwareId>'
        '</tds:GetDeviceInformationResponse>'
    )


def get_capabilities(dev: OnvifDevice) -> str:
    return (
        '<tds:GetCapabilitiesResponse><tds:Capabilities>'
        f'<tt:Device><tt:XAddr>{escape(dev.xaddr("device"))}</tt:XAddr></tt:Device>'
        f'<tt:Media><tt:XAddr>{escape(dev.xaddr("media"))}</tt:XAddr>'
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
                f'<tds:XAddr>{escape(dev.xaddr(service))}</tds:XAddr>'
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
        escape(f"onvif://www.onvif.org/name/{dev.name.replace(' ', '_')}"),
        escape(f"onvif://www.onvif.org/hardware/{dev.model}"),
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
        f'<tt:Name>{escape(dev.name)}</tt:Name>'
        f'{_vsc_xml()}{_vec_xml()}'
        '</trt:Profiles></trt:GetProfilesResponse>'
    )


def get_stream_uri(dev: OnvifDevice) -> str:
    return (
        '<trt:GetStreamUriResponse><trt:MediaUri>'
        f'<tt:Uri>{escape(dev.stream_uri)}</tt:Uri>'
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
