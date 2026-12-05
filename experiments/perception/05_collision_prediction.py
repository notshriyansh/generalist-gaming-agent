
from dataclasses import dataclass


@dataclass
class Player:
    x: float
    y: float
    width: float
    height: float


@dataclass
class Obstacle:
    x: float
    y: float
    width: float
    height: float
    velocity_x: float
    velocity_y: float


def estimate_collision_time(
    player: Player,
    obstacle: Obstacle,
):
    """
    Estimate the first time the obstacle's bounding box
    overlaps the player's bounding box.

    Assumes constant obstacle velocity and a stationary player.
    """

    horizontal_limit = (
        player.width + obstacle.width
    ) / 2

    horizontal_distance = abs(
        obstacle.x - player.x
    )

    if horizontal_distance >= horizontal_limit:
        return None

    vertical_distance = (
        player.y - obstacle.y
    )

    vertical_limit = (
        player.height + obstacle.height
    ) / 2

    if abs(vertical_distance) <= vertical_limit:
        return 0.0

    if obstacle.velocity_y <= 0:
        return None

    time_to_overlap = (
        vertical_distance - vertical_limit
    ) / obstacle.velocity_y

    return max(0.0, time_to_overlap)


player = Player(
    x=319.5,
    y=527.5,
    width=32,
    height=32,
)

obstacle = Obstacle(
    x=315.5,
    y=496.5,
    width=20,
    height=18,
    velocity_x=0,
    velocity_y=239,
)

result = estimate_collision_time(player, obstacle)

print("Estimated time to collision:", result, "seconds")
