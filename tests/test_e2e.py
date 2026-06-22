# tests/test_e2e.py
import subprocess
import sys
import numpy as np
import cv2


def _make_clip(path, n=60, h=64, w=64, fps=30.0):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for i in range(n):
        f = np.full((h, w, 3), 128, dtype=np.uint8)
        f[20:40, 20:40, :] = 128 + int(4 * np.sin(2 * np.pi * 0.5 * i / fps))
        vw.write(f)
    vw.release()


def test_cli_processes_file(tmp_path):
    src = str(tmp_path / "in.mp4")
    dst = str(tmp_path / "out.mp4")
    _make_clip(src, n=60)
    result = subprocess.run(
        [sys.executable, "realtime_evm.py", src, dst, "--fps", "30"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    cap = cv2.VideoCapture(dst)
    count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        count += 1
    cap.release()
    assert count == 60


def test_cli_errors_on_missing_input(tmp_path):
    result = subprocess.run(
        [sys.executable, "realtime_evm.py",
         str(tmp_path / "nope.mp4"), str(tmp_path / "out.mp4")],
        capture_output=True, text=True)
    assert result.returncode == 1


def test_cli_errors_on_unwritable_output(tmp_path):
    src = str(tmp_path / "in.mp4")
    _make_clip(src, n=60)
    dst = str(tmp_path / "nope_dir" / "out.mp4")  # parent dir does not exist
    result = subprocess.run(
        [sys.executable, "realtime_evm.py", src, dst, "--fps", "30"],
        capture_output=True, text=True)
    assert result.returncode == 3, (
        f"expected exit 3, got {result.returncode}; stderr: {result.stderr}")


def test_cli_errors_on_invalid_band(tmp_path):
    src = str(tmp_path / "in.mp4")
    _make_clip(src, n=60)
    dst = str(tmp_path / "out.mp4")
    result = subprocess.run(
        [sys.executable, "realtime_evm.py", src, dst,
         "--low", "1.0", "--high", "0.5", "--fps", "30"],
        capture_output=True, text=True)
    assert result.returncode == 2, (
        f"expected exit 2, got {result.returncode}; stderr: {result.stderr}")
