import numpy as np
from evm.filters import IIRBandpass


def _run(signal, low, high, fps):
    """Drive a scalar signal (as 1x1x1 'pyramids') and return band-pass output."""
    flt = IIRBandpass(low, high, fps)
    out = []
    for s in signal:
        pyr = [np.array([[[s]]], dtype=np.float32)]
        out.append(float(flt.process(pyr)[0][0, 0, 0]))
    return np.array(out)


def test_first_call_returns_zero():
    flt = IIRBandpass(0.2, 1.0, 30.0)
    pyr = [np.full((2, 2, 3), 5.0, dtype=np.float32)]
    out = flt.process(pyr)
    assert np.allclose(out[0], 0.0)


def test_dc_is_rejected():
    out = _run(np.full(300, 7.0), 0.2, 1.0, 30.0)
    assert abs(out[-1]) < 1e-3  # constant input -> ~zero output after settling


def test_in_band_passes_more_than_out_of_band():
    fps, n = 30.0, 600
    t = np.arange(n) / fps
    in_band = np.sin(2 * np.pi * 0.5 * t)    # 0.5 Hz, inside [0.2, 1.0]
    out_band = np.sin(2 * np.pi * 8.0 * t)   # 8 Hz, far above band
    a_in = np.abs(_run(in_band, 0.2, 1.0, fps)[fps_settle:]).max()
    a_out = np.abs(_run(out_band, 0.2, 1.0, fps)[fps_settle:]).max()
    assert a_in > 3 * a_out


fps_settle = 120  # discard settling samples


def test_iirbandpass_accepts_backend_kwarg():
    import numpy as np
    from evm import backend
    from evm.filters import IIRBandpass
    flt = IIRBandpass(0.2, 1.0, 30.0, backend=backend)
    pyr = [np.full((2, 2, 3), 5.0, dtype=np.float32)]
    out = flt.process(pyr)  # first call -> zeros
    assert np.allclose(out[0], 0.0)
