
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_PATH = Path(
    "evaluation/results/off_line_stationary/timeline/frame_18_0.png"
)

OUTPUT_DIR = Path(
    "evaluation/results/off_line_stationary/perception"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image = Image.open(IMAGE_PATH).convert("RGB")
pixels = np.asarray(image)

print("Image dimensions:", image.size)
print("Image array shape:", pixels.shape)


def segment_color(name, mask):
    """
    Extract pixels matching a color classification rule.
    """
    count = int(mask.sum())

    print(f"\n{name}")
    print("Pixel count:", count)

    if count:
        ys, xs = np.where(mask)

        print(
            "Bounding box:",
            {
                "x_min": int(xs.min()),
                "y_min": int(ys.min()),
                "x_max": int(xs.max()),
                "y_max": int(ys.max()),
            },
        )

    mask_image = (mask * 255).astype(np.uint8)

    Image.fromarray(mask_image).save(
        OUTPUT_DIR / f"{name.lower()}_mask.png"
    )


r = pixels[:, :, 0]
g = pixels[:, :, 1]
b = pixels[:, :, 2]

orange_mask = (
    (r > 220)
    & (g > 110)
    & (g < 190)
    & (b < 40)
)

blue_mask = (
    (r < 80)
    & (g > 100)
    & (g < 180)
    & (b > 220)
)

green_mask = (
    (r > 120)
    & (r < 180)
    & (g > 170)
    & (b < 90)
)

purple_mask = (
    (r > 80)
    & (r < 130)
    & (g > 70)
    & (g < 120)
    & (b > 170)
)

segment_color("orange", orange_mask)
segment_color("blue", blue_mask)
segment_color("green", green_mask)
segment_color("purple", purple_mask)
