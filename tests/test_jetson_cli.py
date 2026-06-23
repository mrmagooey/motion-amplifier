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


def test_wants_rtsp_output_detection():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        "evm_jetson",
        str(pathlib.Path(__file__).resolve().parent.parent / "evm_jetson.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.wants_rtsp_output("rtsp://0.0.0.0:8554/evm") is True
    assert mod.wants_rtsp_output("/tmp/out.mp4") is False


def test_cli_rtsp_output_still_env_guarded(tmp_path):
    # On x86 (no CUDA/GStreamer) an rtsp:// output must still hit the env guard
    # and exit 4 — the new sink selection must not crash or bypass the guard.
    import subprocess, sys, pathlib
    script = str(pathlib.Path(__file__).resolve().parent.parent / "evm_jetson.py")
    r = subprocess.run(
        [sys.executable, script, "rtsp://cam/in", "rtsp://0.0.0.0:8554/evm"],
        capture_output=True, text=True)
    assert r.returncode == 4, (r.returncode, r.stderr)
