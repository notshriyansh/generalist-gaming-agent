
from pathlib import Path

from PIL import Image, ImageDraw

from off_line_vision import (
    MAX_MISSED_FRAMES,
    association_cost,
    create_track,
    detect_obstacles,
    update_track,
)


FRAME_DIR = Path(
    "evaluation/results/off_line_stationary/fine_timeline"
)

OUTPUT_DIR = Path(
    "evaluation/results/off_line_collision_prediction"
)

FRAME_INTERVAL = 0.2
FRAME_COUNT = 11
START_TIME = 17.0

PLAYER = {
    "x": 319.5,
    "y": 527.5,
    "width": 32,
    "height": 32,
}

PREDICTION_HORIZON = 1.0


def boxes_overlap(player, obstacle):
    """Check intersection between two axis-aligned bounding boxes."""

    horizontal_overlap = (
        abs(player["x"] - obstacle["x"])
        < (player["width"] + obstacle["width"]) / 2
    )

    vertical_overlap = (
        abs(player["y"] - obstacle["y"])
        < (player["height"] + obstacle["height"]) / 2
    )

    return horizontal_overlap and vertical_overlap


def predict_obstacle_box(track, dt):
    """Predict an obstacle's bounding box after dt seconds."""

    if track["vx"] is None or track["vy"] is None:
        return None

    return {
        "x": track["x"] + track["vx"] * dt,
        "y": track["y"] + track["vy"] * dt,
        "width": track["width"],
        "height": track["height"],
    }



def axis_overlap_interval(
    relative_position,
    relative_velocity,
    combined_half_extent,
):
    """
    Calculate the time interval during which two objects
    overlap along one axis.

    Returns:
        (entry_time, exit_time), or None if they never overlap.
    """

    if abs(relative_velocity) < 1e-9:
        if abs(relative_position) <= combined_half_extent:
            return float("-inf"), float("inf")

        return None


    t1 = (
        -combined_half_extent - relative_position
    ) / relative_velocity

    t2 = (
        combined_half_extent - relative_position
    ) / relative_velocity

    return min(t1, t2), max(t1, t2)


def estimate_collision(track, player):
    """
    Calculate the earliest collision time between
    a stationary player and a moving obstacle.

    Uses continuous collision detection for
    axis-aligned bounding boxes.
    """

    if track["velocity_samples"] < 2:
        return None

    relative_x = track["x"] - player["x"]
    relative_y = track["y"] - player["y"]

    relative_vx = track["vx"]
    relative_vy = track["vy"]

    combined_half_width = (
        player["width"] + track["width"]
    ) / 2

    combined_half_height = (
        player["height"] + track["height"]
    ) / 2

    x_interval = axis_overlap_interval(
        relative_x,
        relative_vx,
        combined_half_width,
    )

    y_interval = axis_overlap_interval(
        relative_y,
        relative_vy,
        combined_half_height,
    )

    if x_interval is None or y_interval is None:
        return None

    entry_time = max(
        x_interval[0],
        y_interval[0],
    )

    exit_time = min(
        x_interval[1],
        y_interval[1],
    )

    if exit_time < max(entry_time, 0.0):
        return None

    collision_time = max(entry_time, 0.0)

    if collision_time > PREDICTION_HORIZON:
        return None

    return collision_time

def draw_box(draw, box, outline, width=2):
    half_width = box["width"] / 2
    half_height = box["height"] / 2

    draw.rectangle(
        (
            box["x"] - half_width,
            box["y"] - half_height,
            box["x"] + half_width,
            box["y"] + half_height,
        ),
        outline=outline,
        width=width,
    )


def run_experiment():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tracks = {}
    next_track_id = 1

    for frame_index in range(FRAME_COUNT):
        path = FRAME_DIR / f"frame_{frame_index:02d}.png"
        timestamp = START_TIME + frame_index * FRAME_INTERVAL

        if not path.exists():
            raise FileNotFoundError(f"Missing frame: {path}")

        image = Image.open(path).convert("RGB")
        detections = detect_obstacles(path)

        candidates = []

        for track_id, track in tracks.items():
            if track["missed_frames"] > MAX_MISSED_FRAMES:
                continue

            for detection_index, detection in enumerate(detections):
                cost = association_cost(
                    track, detection, timestamp
                )

                if cost is not None:
                    candidates.append((
                        cost,
                        track_id,
                        detection_index,
                    ))

        candidates.sort()

        matched_tracks = set()
        matched_detections = set()

        for cost, track_id, detection_index in candidates:
            if track_id in matched_tracks:
                continue

            if detection_index in matched_detections:
                continue

            update_track(
                tracks[track_id],
                detections[detection_index],
                timestamp,
            )

            matched_tracks.add(track_id)
            matched_detections.add(detection_index)

        for track_id, track in list(tracks.items()):
            if track_id not in matched_tracks:
                track["missed_frames"] += 1

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue

            tracks[next_track_id] = create_track(
                next_track_id,
                detection,
                timestamp,
            )

            next_track_id += 1

        tracks = {
            track_id: track
            for track_id, track in tracks.items()
            if track["missed_frames"] <= MAX_MISSED_FRAMES
        }

        draw = ImageDraw.Draw(image)

        draw_box(draw, PLAYER, "cyan", width=3)

        print(f"\nFrame {frame_index:02d} t={timestamp:.1f}s")

        for track_id, track in sorted(tracks.items()):
            if track["velocity_samples"] < 2:
                continue

            obstacle = {
                "x": track["x"],
                "y": track["y"],
                "width": track["width"],
                "height": track["height"],
            }

            draw_box(draw, obstacle, "red")

            collision_time = estimate_collision(track, PLAYER)

            if collision_time is None:
                print(f"  Track {track_id}: no collision predicted")
                continue

            predicted = predict_obstacle_box(
                track, collision_time
            )

            draw_box(draw, predicted, "yellow", width=3)

            print(
                f"  Track {track_id}: "
                f"predicted collision in {collision_time:.3f}s"
            )

        output_path = OUTPUT_DIR / f"frame_{frame_index:02d}.png"
        image.save(output_path)

    print(f"\nVisualization saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_experiment()
