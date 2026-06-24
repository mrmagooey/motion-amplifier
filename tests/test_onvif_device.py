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
