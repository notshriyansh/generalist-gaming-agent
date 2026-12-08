
import pytest

from collision import (
    axis_overlap_interval,
    estimate_collision_time,
)


PLAYER = {
    "x": 200,
    "y": 300,
    "width": 32,
    "height": 32,
}

OBSTACLE = {
    "x": 200,
    "y": 100,
    "width": 32,
    "height": 32,
}


def velocity(x=0, y=0):
    return {"x": x, "y": y}


def test_axis_interval_for_approaching_objects():
    result = axis_overlap_interval(-200, 240, 32)

    assert result == pytest.approx(
        (168 / 240, 232 / 240)
    )


def test_axis_interval_for_separating_objects():
    result = axis_overlap_interval(-200, -240, 32)

    assert result[1] < 0


def test_axis_interval_when_objects_never_overlap():
    result = axis_overlap_interval(100, 0, 32)

    assert result is None


def test_axis_interval_when_already_overlapping():
    result = axis_overlap_interval(10, 0, 32)

    assert result == (float("-inf"), float("inf"))


def test_stationary_player_and_approaching_obstacle():
    result = estimate_collision_time(
        PLAYER,
        velocity(),
        OBSTACLE,
        velocity(y=240),
    )

    assert result == pytest.approx(168 / 240)


def test_player_moving_toward_obstacle():
    result = estimate_collision_time(
        PLAYER,
        velocity(y=-120),
        OBSTACLE,
        velocity(y=240),
    )

    assert result == pytest.approx(168 / 360)


def test_player_and_obstacle_moving_together():
    result = estimate_collision_time(
        PLAYER,
        velocity(y=240),
        OBSTACLE,
        velocity(y=240),
    )

    assert result is None


def test_player_moving_away_from_obstacle():
    result = estimate_collision_time(
        PLAYER,
        velocity(y=300),
        OBSTACLE,
        velocity(y=240),
    )

    assert result is None


def test_obstacle_catches_up_to_player():
    result = estimate_collision_time(
        PLAYER,
        velocity(y=120),
        OBSTACLE,
        velocity(y=240),
        horizon=2.0,
    )

    assert result == pytest.approx(168 / 120)


def test_obstacle_receding_from_player():
    result = estimate_collision_time(
        PLAYER,
        velocity(),
        OBSTACLE,
        velocity(y=-240),
    )

    assert result is None


def test_crossing_trajectories():
    player = {
        "x": 100,
        "y": 100,
        "width": 20,
        "height": 20,
    }

    obstacle = {
        "x": 200,
        "y": 100,
        "width": 20,
        "height": 20,
    }

    result = estimate_collision_time(
        player,
        velocity(x=100),
        obstacle,
        velocity(),
        horizon=2.0,
    )

    assert result == pytest.approx(0.8)


def test_no_collision_within_prediction_horizon():
    result = estimate_collision_time(
        PLAYER,
        velocity(),
        OBSTACLE,
        velocity(y=240),
        horizon=0.5,
    )

    assert result is None


def test_collision_when_boxes_already_overlap():
    result = estimate_collision_time(
        PLAYER,
        velocity(),
        {
            "x": 200,
            "y": 310,
            "width": 32,
            "height": 32,
        },
        velocity(),
    )

    assert result == 0.0


def test_rejects_negative_horizon():
    with pytest.raises(ValueError):
        estimate_collision_time(
            PLAYER,
            velocity(),
            OBSTACLE,
            velocity(y=240),
            horizon=-1,
        )


def test_rejects_negative_box_dimensions():
    invalid_player = {
        "x": 200,
        "y": 300,
        "width": -32,
        "height": 32,
    }

    with pytest.raises(ValueError):
        estimate_collision_time(
            invalid_player,
            velocity(),
            OBSTACLE,
            velocity(y=240),
        )
