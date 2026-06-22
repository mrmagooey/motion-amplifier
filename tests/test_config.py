import pytest
from evm.config import EVMConfig, level_gains


def test_defaults_are_breathing_preset():
    c = EVMConfig()
    assert (c.low_hz, c.high_hz, c.alpha, c.levels, c.lambda_c) == (0.2, 1.0, 20.0, 4, 16.0)
    assert c.fps == 0.0 and c.luma_only is False


def test_validate_rejects_inverted_band():
    with pytest.raises(ValueError):
        EVMConfig(low_hz=1.0, high_hz=0.5).validate(30.0)


def test_validate_rejects_above_nyquist():
    with pytest.raises(ValueError):
        EVMConfig(low_hz=0.2, high_hz=20.0).validate(30.0)  # nyquist=15


def test_validate_accepts_breathing_at_30fps():
    EVMConfig().validate(30.0)  # no raise


def test_level_gains_zero_at_extremes_and_bounded():
    shapes = [(480, 640), (240, 320), (120, 160), (60, 80), (30, 40)]
    gains = level_gains(shapes, alpha=20.0, lambda_c=16.0)
    assert len(gains) == 5
    assert gains[0] == 0.0 and gains[-1] == 0.0
    assert all(0.0 <= g <= 20.0 for g in gains)
    assert any(g > 0.0 for g in gains[1:-1])  # interior levels actually amplify
