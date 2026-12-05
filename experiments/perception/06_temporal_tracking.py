
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


FRAME_DIR = Path(
    "evaluation/results/off_line_stationary/fine_timeline"
)

FRAME_INTERVAL = 0.2

MIN_AREA = 150
MAX_X_DISTANCE = 15
MAX_PREDICTION_ERROR = 20

FRAME_COUNT = 11


def detect_obstacles(path):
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


tracks = {}
next_track_id = 1

for frame_index in range(FRAME_COUNT):
    path = FRAME_DIR / f"frame_{frame_index:02d}.png"
    detections = detect_obstacles(path)

    timestamp = 17.0 + frame_index * FRAME_INTERVAL

    candidates = []

    for track_id, track in tracks.items():
        previous = track[-1]

        predicted_y = previous["y"] + 240 * FRAME_INTERVAL

        for detection_index, detection in enumerate(detections):
            x_error = abs(detection["x"] - previous["x"])
            y_error = abs(detection["y"] - predicted_y)

            if (
                x_error <= MAX_X_DISTANCE
                and y_error <= MAX_PREDICTION_ERROR
            ):
                candidates.append((
                    x_error + y_error,
                    track_id,
                    detection_index,
                ))

    candidates.sort()

    matched_tracks = set()
    matched_detections = set()

    for _, track_id, detection_index in candidates:
        if track_id in matched_tracks:
            continue

        if detection_index in matched_detections:
            continue

        detection = detections[detection_index]

        tracks[track_id].append({
            **detection,
            "time": timestamp,
        })

        matched_tracks.add(track_id)
        matched_detections.add(detection_index)

    for detection_index, detection in enumerate(detections):
        if detection_index in matched_detections:
            continue

        tracks[next_track_id] = [{
            **detection,
            "time": timestamp,
        }]

        next_track_id += 1

    print(
        f"Frame {frame_index:02d} "
        f"t={timestamp:.1f}s "
        f"detections={len(detections)} "
        f"active_tracks={len(tracks)}"
    )


print("\n=== TRACK SUMMARY ===")

for track_id, observations in tracks.items():
    if len(observations) < 2:
        continue

    first = observations[0]
    last = observations[-1]

    elapsed = last["time"] - first["time"]

    vx = (last["x"] - first["x"]) / elapsed
    vy = (last["y"] - first["y"]) / elapsed

    print(
        f"Track {track_id}: "
        f"observations={len(observations)}, "
        f"velocity=({vx:.1f}, {vy:.1f}) px/s"
    )
