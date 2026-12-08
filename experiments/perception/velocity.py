def update_ema(previous, measured, alpha=0.5):
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")

    if previous is None:
        return measured

    return alpha * measured + (1 - alpha) * previous


def estimate_velocity(previous_position, current_position, dt):
    if dt <= 0:
        raise ValueError("dt must be positive")

    return (current_position - previous_position) / dt