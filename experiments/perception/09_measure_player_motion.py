
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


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


def find_components(mask):
    """Find 8-connected components in a binary mask."""
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components = []

    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue

            queue = deque([(y, x)])
            visited[y, x] = True

            min_x = max_x = x
            min_y = max_y = y
            area = 0

            while queue:
                cy, cx = queue.popleft()
                area += 1

                min_x = min(min_x, cx)
                max_x = max(max_x, cx)
                min_y = min(min_y, cy)
                max_y = max(max_y, cy)

                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue

                        ny, nx = cy + dy, cx + dx

                        if (
                            0 <= ny < height
                            and 0 <= nx < width
                            and mask[ny, nx]
                            and not visited[ny, nx]
                        ):
                            visited[ny, nx] = True
                            queue.append((ny, nx))

            component_width = max_x - min_x + 1
            component_height = max_y - min_y + 1

            components.append({
                "x": min_x,
                "y": min_y,
                "width": component_width,
                "height": component_height,
                "area": area,
            })

    return components


def detect_player_center(path):
    image = Image.open(path).convert("RGB")
    pixels = np.asarray(image)

    region = pixels[
        ROI["y_min"]:ROI["y_max"],
        ROI["x_min"]:ROI["x_max"],
    ]

    r = region[:, :, 0]
    g = region[:, :, 1]
    b = region[:, :, 2]

    blue = (b > 170) & (r < 100) & (g < 180)
    purple = (r > 80) & (b > 120) & (g < 130)

    mask = blue | purple
    components = find_components(mask)

    candidates = []

    for component in components:
        w = component["width"]
        h = component["height"]

        if not (
            MIN_WIDTH <= w <= MAX_WIDTH
            and MIN_HEIGHT <= h <= MAX_HEIGHT
            and component["area"] >= MIN_AREA
        ):
            continue

        aspect_error = abs(w - h)

        candidates.append((
            aspect_error,
            component["area"],
            component,
        ))

    if not candidates:
        return None

    _, _, player = min(
        candidates,
        key=lambda item: (item[0], abs(item[1] - 900)),
    )

    x_center = (
        player["x"] + player["width"] / 2 - 0.5
        + ROI["x_min"]
    )
    y_center = (
        player["y"] + player["height"] / 2 - 0.5
        + ROI["y_min"]
    )

    return x_center, y_center, player


def analyze_direction(directory, actual_key):
    paths = sorted(
        path
        for path in directory.glob("frame_*.png")
        if path.stem.replace("frame_", "").replace(".", "", 1).isdigit()
    )

    print(f"\n=== {directory.name.upper()} | {actual_key} ===")

    measurements = []

    for path in paths:
        timestamp = float(path.stem.replace("frame_", ""))
        result = detect_player_center(path)

        if result is None:
            print(f"{timestamp:.2f}s: player not detected")
            continue

        x, y, component = result
        measurements.append((timestamp, x))

        print(
            f"{timestamp:.2f}s | "
            f"x={x:.1f} | y={y:.1f} | "
            f"bbox={component['width']}x{component['height']} | "
            f"area={component['area']}"
        )

    print("\nDisplacement between consecutive detections:")

    for previous, current in zip(
        measurements,
        measurements[1:],
    ):
        t1, x1 = previous
        t2, x2 = current

        dt = t2 - t1
        dx = x2 - x1

        if dt <= 0:
            continue

        print(
            f"{t1:.2f}s -> {t2:.2f}s | "
            f"dx={dx:+.1f}px | "
            f"velocity={dx / dt:+.1f}px/s"
        )


if __name__ == "__main__":
    analyze_direction(FRAME_DIR / "right", "ArrowLeft")
    analyze_direction(FRAME_DIR / "left", "ArrowRight")
