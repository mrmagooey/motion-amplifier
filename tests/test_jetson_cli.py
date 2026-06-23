import subprocess
import sys


def test_cli_missing_args_is_usage_error():
    r = subprocess.run([sys.executable, "evm_jetson.py"],
                       capture_output=True, text=True)
    assert r.returncode == 2  # argparse usage error


def test_cli_exits_4_when_environment_unavailable(tmp_path):
    # On this x86 machine there is no CUDA and no GStreamer, so the env guard
    # must exit 4 with a clear message rather than crashing.
    r = subprocess.run(
        [sys.executable, "evm_jetson.py", "in.mp4", str(tmp_path / "out.mp4")],
        capture_output=True, text=True)
    assert r.returncode == 4, (r.returncode, r.stderr)
    assert "unavailable" in r.stderr.lower() or "missing" in r.stderr.lower()
