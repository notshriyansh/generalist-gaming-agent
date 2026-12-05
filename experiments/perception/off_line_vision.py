
from collections import deque

import numpy as np
from PIL import Image


MIN_AREA = 150

MAX_INITIAL_DY = 100.0
MAX_PREDICTION_ERROR = 30.0
MAX_X_DISTANCE = 20.0
MAX_MISSED_FRAMES = 2


def detect_obstacles(path):
    """Detect orange connected components in one screenshot."""

    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image)

    r = pixels[:, :, 0]
    g = pixels[:, :, 1]
    b = pixels[:, :, 2]

    mask = (
        (r > 220)
        & (g > 110)
        & (g < 190)
        & (b < 40)
    )

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    detections = []

    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue

            queue = deque([(y, x)])
            visited[y, x] = True

            xs, ys = [], []

            while queue:
                cy, cx = queue.popleft()
                xs.append(cx)
                ys.append(cy)

                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx

                        if (
                            0 <= ny < height
                            and 0 <= nx < width
                            and mask[ny, nx]
                            and not visited[ny, nx]
                        ):
                            visited[ny, nx] = True
                            queue.append((ny, nx))

            area = len(xs)

            if area < MIN_AREA:
                continue

            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)

            detections.append({
                "x": (x_min + x_max) / 2,
                "y": (y_min + y_max) / 2,
                "area": area,
                "width": x_max - x_min + 1,
                "height": y_max - y_min + 1,
            })

    return detections


def predict_position(track, timestamp):
    """Predict a track's position at a future timestamp."""

    dt = timestamp - track["time"]

    if track["vx"] is None or track["vy"] is None:
        return track["x"], track["y"]

    return (
        track["x"] + track["vx"] * dt,
        track["y"] + track["vy"] * dt,
    )


def association_cost(track, detection, timestamp):
    """Return a matching cost, or None if the match is implausible."""

    predicted_x, predicted_y = predict_position(
        track, timestamp
    )

    dx = abs(detection["x"] - predicted_x)
    dy = detection["y"] - predicted_y

    if dx > MAX_X_DISTANCE:
        return None

    if track["observations"] == 1:
        if not 0 <= dy <= MAX_INITIAL_DY:
            return None
    else:
        if abs(dy) > MAX_PREDICTION_ERROR:
            return None

    return dx + abs(dy)


def create_track(track_id, detection, timestamp):
    """Initialize a track from its first detection."""

    return {
        "id": track_id,
        "x": detection["x"],
        "y": detection["y"],
        "vx": None,
        "vy": None,
        "time": timestamp,
        "observations": 1,
        "missed_frames": 0,
        "width": detection["width"],
        "height": detection["height"],
        "velocity_samples": 0,
    }


def update_track(track, detection, timestamp):
    """Update position and exponentially smoothed velocity."""

    dt = timestamp - track["time"]

    if dt <= 0:
        raise ValueError(
            f"Timestamp must increase. Previous={track['time']}, "
            f"current={timestamp}"
        )

    measured_vx = (detection["x"] - track["x"]) / dt
    measured_vy = (detection["y"] - track["y"]) / dt

    track["velocity_samples"] += 1

    if track["vx"] is None:
        track["vx"] = measured_vx
        track["vy"] = measured_vy
    else:
        alpha = 0.5

        track["vx"] = (
            alpha * measured_vx
            + (1 - alpha) * track["vx"]
        )

        track["vy"] = (
            alpha * measured_vy
            + (1 - alpha) * track["vy"]
        )

    track.update({
        "x": detection["x"],
        "y": detection["y"],
        "time": timestamp,
        "observations": track["observations"] + 1,
        "missed_frames": 0,
        "width": detection["width"],
        "height": detection["height"],
    })
