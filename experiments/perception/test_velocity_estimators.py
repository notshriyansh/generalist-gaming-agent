
import pytest

from velocity import estimate_velocity, update_ema


def test_ema_initializes_from_first_measurement():
    assert update_ema(None, -240) == -240


def test_ema_smooths_velocity_change():
    assert update_ema(-240, 0) == -120


def test_ema_converges_to_zero_after_stop():
    velocity = -240

    for _ in range(8):
        velocity = update_ema(velocity, 0)

    assert abs(velocity) < 1


def test_ema_tracks_direction_change():
    velocity = update_ema(-240, 240)

    assert velocity == 0


def test_ema_rejects_invalid_alpha():
    with pytest.raises(ValueError):
        update_ema(100, 200, alpha=0)

    with pytest.raises(ValueError):
        update_ema(100, 200, alpha=1.1)


def test_estimate_velocity_positive_movement():
    assert estimate_velocity(100, 124, 0.1) == pytest.approx(240)


def test_estimate_velocity_negative_movement():
    assert estimate_velocity(100, 76, 0.1) == pytest.approx(-240)


def test_estimate_velocity_zero_movement():
    assert estimate_velocity(100, 100, 0.1) == 0


def test_estimate_velocity_rejects_zero_dt():
    with pytest.raises(ValueError):
        estimate_velocity(100, 124, 0)


def test_estimate_velocity_rejects_negative_dt():
    with pytest.raises(ValueError):
        estimate_velocity(100, 124, -0.1)
