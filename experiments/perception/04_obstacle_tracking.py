
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


BASE = Path("evaluation/results/off_line_stationary/timeline")

TIMESTAMPS = ["17_0", "18_0", "19_0", "20_0"]


def detect_orange_objects(image):
    pixels = np.asarray(image.convert("RGB"))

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
    objects = []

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

            if area < 150:
                continue

            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)

            objects.append({
                "area": area,
                "center": (
                    (x_min + x_max) / 2,
                    (y_min + y_max) / 2,
                ),
                "bbox": (
                    x_min, y_min, x_max, y_max,
                ),
            })

    return objects


for timestamp in TIMESTAMPS:
    path = BASE / f"frame_{timestamp}.png"

    image = Image.open(path)
    objects = detect_orange_objects(image)

    print(f"\n=== VIDEO TIME {timestamp.replace('_', '.')}s ===")

    for index, obj in enumerate(objects, start=1):
        x, y = obj["center"]

        print(
            f"Obstacle {index}: "
            f"center=({x:.1f}, {y:.1f}), "
            f"area={obj['area']}"
        )
