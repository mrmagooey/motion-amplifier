import re
from evm.onvif.net import detect_lan_ip


def test_detect_lan_ip_returns_ipv4():
    ip = detect_lan_ip()
    assert re.match(r"^\d{1,3}(\.\d{1,3}){3}$", ip), ip
