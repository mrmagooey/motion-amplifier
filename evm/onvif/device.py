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
