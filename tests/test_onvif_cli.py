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
