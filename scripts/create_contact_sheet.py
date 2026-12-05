from pathlib import Path
from PIL import Image, ImageDraw

frames_dir = Path(
    "evaluation/results/off_line_baseline/frames"
)

files = sorted(frames_dir.glob("*.png"))

if not files:
    raise RuntimeError("No frames found")

columns = 4
thumbnail_width = 320
thumbnail_height = 320
label_height = 30

rows = (len(files) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (
        columns * thumbnail_width,
        rows * (thumbnail_height + label_height),
    ),
    "white",
)

draw = ImageDraw.Draw(sheet)

for index, file in enumerate(files):
    image = Image.open(file).convert("RGB")
    image.thumbnail((thumbnail_width, thumbnail_height))

    x = (index % columns) * thumbnail_width
    y = (index // columns) * (thumbnail_height + label_height)

    sheet.paste(image, (x, y))
    draw.text(
        (x + 5, y + thumbnail_height + 5),
        file.name,
        fill="black",
    )

output = Path("evaluation/results/off_line_baseline/contact_sheet.png")
sheet.save(output)

print(f"Created {output}")
print(f"Frames included: {len(files)}")