
from pathlib import Path

import numpy as np
from PIL import Image

from off_line_vision import predict_position, update_track, create_track


FRAME_DIR = Path("evaluation/results/motion_400ms_frames")

ROI = {
    "x_min": 200,
    "x_max": 440,
    "y_min": 450,
    "y_max": 590,
}

MIN_WIDTH = 28
MAX_WIDTH = 36
MIN_HEIGHT = 8
MAX_HEIGHT = 36
MIN_AREA = 250

MAX_X_DISTANCE = 30
MAX_Y_DISTANCE = 20
MAX_MISSED_FRAMES = 2


def detect_player_candidates(path):
    """Detect plausible player-shaped colored components."""

    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image)

    region = pixels[
        ROI["y_min"]:ROI["y_max"],
        ROI["x_min"]:ROI["x_max"],
    ]

    r, g, b = region[:, :, 0], region[:, :, 1], region[:, :, 2]

    mask = (
        ((b > 170) & (r < 100) & (g < 180))
        | ((r > 80) & (b > 120) & (g < 130))
    )

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    candidates = []

    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue

            stack = [(y, x)]
            visited[y, x] = True
            xs, ys = [], []

            while stack:
                cy, cx = stack.pop()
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
                            stack.append((ny, nx))

            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)

            component_width = x_max - x_min + 1
            component_height = y_max - y_min + 1
            area = len(xs)

            if not (
                MIN_WIDTH <= component_width <= MAX_WIDTH
                and MIN_HEIGHT <= component_height <= MAX_HEIGHT
                and area >= MIN_AREA
            ):
                continue

            candidates.append({
                "x": (x_min + x_max) / 2 - 0.5 + ROI["x_min"],
                "y": (y_min + y_max) / 2 - 0.5 + ROI["y_min"],
                "width": component_width,
                "height": component_height,
                "area": area,
            })

    return candidates


def player_association_cost(track, candidate, timestamp):
    """Evaluate position and shape continuity."""

    predicted_x, predicted_y = predict_position(track, timestamp)

    dx = abs(candidate["x"] - predicted_x)
    dy = abs(candidate["y"] - predicted_y)

    if dx > MAX_X_DISTANCE or dy > MAX_Y_DISTANCE:
        return None

    width_change = abs(candidate["width"] - track["width"])

    if width_change > 4:
        return None

    height_change = candidate["height"] - track["height"]

    if height_change > 3:
        return None

    return dx + dy + width_change * 2 + max(0, height_change) * 2


def track_player(paths):
    track = None
    missed_frames = 0
    measurements = []

    for path in paths:
        timestamp = float(path.stem.replace("frame_", ""))
        candidates = detect_player_candidates(path)

        if track is None:
            if not candidates:
                print(f"{timestamp:.2f}s | no initial detection")
                continue

            candidate = min(
                candidates,
                key=lambda item: abs(item["x"] - 319.5),
            )

            track = create_track(1, candidate, timestamp)

            measurements.append((timestamp, candidate["x"]))

            print(
                f"{timestamp:.2f}s | INITIALIZED | "
                f"x={candidate['x']:.1f} "
                f"y={candidate['y']:.1f}"
            )
            continue

        scored = []

        for candidate in candidates:
            cost = player_association_cost(
                track,
                candidate,
                timestamp,
            )

            if cost is not None:
                scored.append((cost, candidate))

        if not scored:
            missed_frames += 1
            track["missed_frames"] = missed_frames

            print(
                f"{timestamp:.2f}s | MISSING | "
                f"missed={missed_frames}"
            )

            if missed_frames > MAX_MISSED_FRAMES:
                print("Track terminated: too many missing detections")
                break

            continue

        _, candidate = min(scored, key=lambda item: item[0])

        previous_x = track["x"]
        previous_time = track["time"]

        dt = timestamp - previous_time

        measured_vx = (
            candidate["x"] - previous_x
        ) / dt

        previous_smoothed_vx = track["vx"]

        update_track(track, candidate, timestamp)
        missed_frames = 0

        measurements.append((timestamp, candidate["x"]))

        print(
            f"{timestamp:.2f}s | TRACKED | "
            f"x={track['x']:.1f} "
            f"y={track['y']:.1f} "
            f"bbox={candidate['width']}x{candidate['height']} | "
            f"raw_vx={measured_vx:+.1f}px/s | "
            f"ema_vx={track['vx']:+.1f}px/s | "
            f"previous_ema={previous_smoothed_vx}"
        )

    return measurements


def main():
    for directory, key in [
        (FRAME_DIR / "right", "ArrowLeft"),
        (FRAME_DIR / "left", "ArrowRight"),
    ]:
        paths = sorted(
            path
            for path in directory.glob("frame_*.png")
            if path.stem.replace("frame_", "").replace(".", "", 1).isdigit()
        )

        print(f"\n{'=' * 60}")
        print(f"{key} | {directory.name}")
        print("=" * 60)

        track_player(paths)


if __name__ == "__main__":
    main()
