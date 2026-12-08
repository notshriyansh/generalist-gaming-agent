
def axis_overlap_interval(
    relative_position,
    relative_velocity,
    combined_half_extent,
):
    """
    Calculate when two objects overlap along one axis.

    Returns (entry_time, exit_time), or None if they
    cannot overlap along this axis.
    """
    if combined_half_extent < 0:
        raise ValueError("combined_half_extent cannot be negative")

    if abs(relative_velocity) < 1e-9:
        if abs(relative_position) <= combined_half_extent:
            return float("-inf"), float("inf")

        return None

    t1 = (
        -combined_half_extent - relative_position
    ) / relative_velocity

    t2 = (
        combined_half_extent - relative_position
    ) / relative_velocity

    return min(t1, t2), max(t1, t2)


def estimate_collision_time(
    player,
    player_velocity,
    obstacle,
    obstacle_velocity,
    horizon=1.0,
):
    """
    Calculate the earliest collision time between two moving
    axis-aligned bounding boxes using continuous collision detection.

    Positions represent box centers.
    Velocities are in pixels per second.
    Dimensions are in pixels.

    Returns:
        Earliest collision time in seconds, or None.
    """
    if horizon < 0:
        raise ValueError("horizon cannot be negative")

    for box in (player, obstacle):
        if box["width"] < 0 or box["height"] < 0:
            raise ValueError("Box dimensions cannot be negative")

    relative_x = obstacle["x"] - player["x"]
    relative_y = obstacle["y"] - player["y"]

    relative_vx = (
        obstacle_velocity["x"] - player_velocity["x"]
    )
    relative_vy = (
        obstacle_velocity["y"] - player_velocity["y"]
    )

    combined_half_width = (
        player["width"] + obstacle["width"]
    ) / 2

    combined_half_height = (
        player["height"] + obstacle["height"]
    ) / 2

    x_interval = axis_overlap_interval(
        relative_x,
        relative_vx,
        combined_half_width,
    )

    y_interval = axis_overlap_interval(
        relative_y,
        relative_vy,
        combined_half_height,
    )

    if x_interval is None or y_interval is None:
        return None

    entry_time = max(
        x_interval[0],
        y_interval[0],
    )

    exit_time = min(
        x_interval[1],
        y_interval[1],
    )

    collision_time = max(entry_time, 0.0)

    if exit_time < collision_time:
        return None

    if collision_time > horizon:
        return None

    return collision_time
