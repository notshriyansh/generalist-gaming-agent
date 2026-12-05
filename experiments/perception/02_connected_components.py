
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


MASK_DIR = Path(
    "evaluation/results/off_line_stationary/perception"
)


def connected_components(mask):
    """
    Find 8-connected components in a binary mask.

    Returns each component's area and bounding box.
    """
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)

    components = []

    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue

            queue = deque([(y, x)])
            visited[y, x] = True

            area = 0
            min_x = max_x = x
            min_y = max_y = y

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

                        ny = cy + dy
                        nx = cx + dx

                        if not (
                            0 <= ny < height
                            and 0 <= nx < width
                        ):
                            continue

                        if mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            queue.append((ny, nx))

            components.append({
                "area": area,
                "bbox": (
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                ),
                "width": max_x - min_x + 1,
                "height": max_y - min_y + 1,
                "center": (
                    (min_x + max_x) / 2,
                    (min_y + max_y) / 2,
                ),
            })

    return sorted(
        components,
        key=lambda component: component["area"],
        reverse=True,
    )


for color in ("blue", "orange", "green", "purple"):
    path = MASK_DIR / f"{color}_mask.png"

    mask = np.asarray(
        Image.open(path).convert("L")
    ) > 0

    components = connected_components(mask)

    print(f"\n=== {color.upper()} ===")
    print(f"Components found: {len(components)}")

    for index, component in enumerate(components, start=1):
        print(
            f"{index}. "
            f"area={component['area']}, "
            f"bbox={component['bbox']}, "
            f"size={component['width']}x{component['height']}, "
            f"center={component['center']}"
        )
