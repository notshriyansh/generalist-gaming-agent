
from pathlib import Path

from PIL import Image, ImageDraw


FRAME_DIR = Path(
    "evaluation/results/motion_400ms_frames"
)

OUTPUT_DIR = Path(
    "evaluation/results/motion_400ms_contact_sheets"
)

DIRECTIONS = ["right", "left"]

COLUMNS = 4
CELL_WIDTH = 320
CELL_HEIGHT = 360


def create_contact_sheet(direction):
    paths = sorted(
        (FRAME_DIR / direction).glob("*.png")
    )

    if not paths:
        raise FileNotFoundError(
            f"No frames found for {direction}"
        )

    rows = (len(paths) + COLUMNS - 1) // COLUMNS

    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_WIDTH, rows * CELL_HEIGHT),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for index, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((CELL_WIDTH, CELL_HEIGHT - 30))

        x = (index % COLUMNS) * CELL_WIDTH
        y = (index // COLUMNS) * CELL_HEIGHT

        sheet.paste(image, (x, y + 25))

        draw.text(
            (x + 5, y + 5),
            path.stem,
            fill="black",
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = OUTPUT_DIR / f"{direction}.png"
    sheet.save(output)

    print(f"Saved: {output}")


if __name__ == "__main__":
    for direction in DIRECTIONS:
        create_contact_sheet(direction)
