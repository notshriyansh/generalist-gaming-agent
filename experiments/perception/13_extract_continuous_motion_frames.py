
import subprocess
from pathlib import Path

FFMPEG = (
    "data/competition/kit/browsers/"
    "ffmpeg-1011/ffmpeg-linux"
)

VIDEOS = {
    "right": (
        "evaluation/results/off_line_motion_right_1000ms/"
        "page@7cdf800851426968e458d73a2470a0bb.webm"
    ),
    "left": (
        "evaluation/results/off_line_motion_left_1000ms/"
        "page@43b9a7b3142b0f06d5a23d4025969ff1.webm"
    ),
}

TIMESTAMPS = [
    round(16.0 + i * 0.1, 2)
    for i in range(41)
]

OUTPUT = Path(
    "evaluation/results/motion_1000ms_frames"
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
