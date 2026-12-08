
import subprocess
from pathlib import Path

FFMPEG = (
    "data/competition/kit/browsers/"
    "ffmpeg-1011/ffmpeg-linux"
)

VIDEOS = {
    "right": (
        "evaluation/results/off_line_motion_right_400ms/"
        "page@e2d1e5c23d91f7bc6b329b6c50616743.webm"
    ),
    "left": (
        "evaluation/results/off_line_motion_left_400ms/"
        "page@4b42175f6dd41929f440d5c2c873f1d8.webm"
    ),
}

TIMESTAMPS = [
    round(16.0 + i * 0.1, 2)
    for i in range(26)
]

OUTPUT = Path(
    "evaluation/results/motion_400ms_frames"
)


def main():
    for direction, video in VIDEOS.items():
        output_dir = OUTPUT / direction
        output_dir.mkdir(parents=True, exist_ok=True)

        for timestamp in TIMESTAMPS:
            output = output_dir / f"frame_{timestamp:.2f}.png"

            subprocess.run(
                [
                    FFMPEG,
                    "-hide_banner",
                    "-loglevel", "error",
                    "-ss", str(timestamp),
                    "-i", video,
                    "-frames:v", "1",
                    "-y", str(output),
                ],
                check=True,
            )

            print(f"Extracted {output}")


if __name__ == "__main__":
    main()
