
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path("evaluation/results/motion_1000ms_frames")

spec = importlib.util.spec_from_file_location(
    "measure_player_motion",
    "experiments/perception/09_measure_player_motion.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

detect_player_center = module.detect_player_center

module.ROI = {
    "x_min": 0,
    "x_max": 640,
    "y_min": 450,
    "y_max": 590,
}

module.MIN_WIDTH = 28
module.MAX_WIDTH = 36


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
            f"bbox={component['width']}x{component['height']}"
        )

    print("\nDisplacement between consecutive detections:")

    for previous, current in zip(measurements, measurements[1:]):
        t1, x1 = previous
        t2, x2 = current

        dt = t2 - t1
        if dt <= 0:
            continue

        dx = x2 - x1

        print(
            f"{t1:.2f}s -> {t2:.2f}s | "
            f"dx={dx:+.1f}px | "
            f"velocity={dx / dt:+.1f}px/s"
        )

    moving_measurements = [
        (timestamp, x)
        for timestamp, x in measurements
        if 16.2 <= timestamp <= 17.2
    ]

    if len(moving_measurements) >= 2:
        times = np.array([item[0] for item in moving_measurements])
        positions = np.array([item[1] for item in moving_measurements])

        velocity, intercept = np.polyfit(times, positions, 1)

        print(
            f"\nLinear regression velocity: "
            f"{velocity:+.2f} px/s"
        )

    for previous, current in zip(measurements, measurements[1:]):
        t1, x1 = previous
        t2, x2 = current

        dt = t2 - t1
        if dt <= 0:
            continue

        dx = x2 - x1

        print(
            f"{t1:.2f}s -> {t2:.2f}s | "
            f"dx={dx:+.1f}px | "
            f"velocity={dx / dt:+.1f}px/s"
        )


if __name__ == "__main__":
    analyze_direction(ROOT / "right", "ArrowRight")
    analyze_direction(ROOT / "left", "ArrowLeft")
