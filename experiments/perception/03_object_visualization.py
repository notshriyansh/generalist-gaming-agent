
from pathlib import Path
from collections import deque

import numpy as np
from PIL import Image, ImageDraw


BASE = Path("evaluation/results/off_line_stationary")
IMAGE_PATH = BASE / "timeline/frame_18_0.png"
MASK_DIR = BASE / "perception"

image = Image.open(IMAGE_PATH).convert("RGB")
pixels = np.asarray(image)

r, g, b = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]


def get_mask(color):
    if color == "blue":
        return (
            (r < 80) & (g > 100)
            & (g < 180) & (b > 220)
        )

    if color == "orange":
        return (
            (r > 220) & (g > 110)
            & (g < 190) & (b < 40)
        )

    if color == "green":
        return (
            (r > 120) & (r < 180)
            & (g > 170) & (b < 90)
        )

    raise ValueError(color)


def components(mask):
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    result = []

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

            result.append({
                "area": len(xs),
                "bbox": (
                    min(xs), min(ys),
                    max(xs), max(ys),
                ),
                "center": (
                    (min(xs) + max(xs)) / 2,
                    (min(ys) + max(ys)) / 2,
                ),
            })

    return result


draw = ImageDraw.Draw(image)

for color in ("blue", "orange", "green"):
    detected = components(get_mask(color))

    for obj in detected:
        x1, y1, x2, y2 = obj["bbox"]
        area = obj["area"]

        if color == "blue":
            if area >= 700:
                label = "PLAYER"
            elif area >= 150:
                label = "BLUE REGION"
            else:
                continue

        elif color == "orange":
            label = "OBSTACLE"

        else:
            label = "SAFE LINE"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline={
                "blue": "cyan",
                "orange": "red",
                "green": "lime",
            }[color],
            width=2,
        )

        draw.text(
            (x1, max(0, y1 - 12)),
            label,
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )

output = BASE / "perception" / "object_visualization.png"
image.save(output)

print(f"Saved visualization: {output}")
