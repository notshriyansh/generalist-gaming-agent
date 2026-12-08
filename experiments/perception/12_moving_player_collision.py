
from pathlib import Path

from PIL import Image, ImageDraw

from collision import estimate_collision_time
from off_line_vision import (
    MAX_MISSED_FRAMES,
    association_cost,
    create_track,
    detect_obstacles,
    update_track,
)
from importlib.util import spec_from_file_location, module_from_spec


PLAYER_MODULE_PATH = (
    Path(__file__).parent / "10_player_tracking.py"
)
spec = spec_from_file_location(
    "player_tracking",
    PLAYER_MODULE_PATH,
)
player_module = module_from_spec(spec)
spec.loader.exec_module(player_module)

detect_player_candidates = player_module.detect_player_candidates
player_association_cost = player_module.player_association_cost


ROOT = Path("evaluation/results/motion_1000ms_frames")
OUTPUT_ROOT = Path("evaluation/results/off_line_moving_collision")

PLAYER_WIDTH = 32
PLAYER_HEIGHT = 32
PREDICTION_HORIZON = 1.0


def make_box(track, width=None, height=None):
    return {
        "x": track["x"],
        "y": track["y"],
        "width": width if width is not None else track["width"],
        "height": height if height is not None else track["height"],
    }


def make_velocity(vx, vy):
    return {"x": vx, "y": vy}


def draw_box(draw, box, color, width=2):
    left = box["x"] - box["width"] / 2
    top = box["y"] - box["height"] / 2
    right = box["x"] + box["width"] / 2
    bottom = box["y"] + box["height"] / 2

    draw.rectangle(
        (left, top, right, bottom),
        outline=color,
        width=width,
    )


def associate_tracks(
    tracks,
    detections,
    timestamp,
    cost_function,
    allow_new_tracks=True,
):
    candidates = []

    for track_id, track in tracks.items():
        if track["missed_frames"] > MAX_MISSED_FRAMES:
            continue

        for detection_index, detection in enumerate(detections):
            cost = cost_function(
                track,
                detection,
                timestamp,
            )

            if cost is not None:
                candidates.append(
                    (cost, track_id, detection_index)
                )

    candidates.sort()

    matched_tracks = set()
    matched_detections = set()

    for _, track_id, detection_index in candidates:
        if track_id in matched_tracks:
            continue

        if detection_index in matched_detections:
            continue

        track = tracks[track_id]
        detection = detections[detection_index]

        previous_x = track["x"]
        previous_y = track["y"]
        previous_time = track["time"]

        dt = timestamp - previous_time

        raw_vx = (detection["x"] - previous_x) / dt
        raw_vy = (detection["y"] - previous_y) / dt

        update_track(track, detection, timestamp)

        track["raw_vx"] = raw_vx
        track["raw_vy"] = raw_vy

        matched_tracks.add(track_id)
        matched_detections.add(detection_index)

    for track_id, track in tracks.items():
        if track_id not in matched_tracks:
            track["missed_frames"] += 1

    if allow_new_tracks:
        next_track_id = max(tracks.keys(), default=0) + 1

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue

            tracks[next_track_id] = create_track(
                next_track_id,
                detection,
                timestamp,
            )

            tracks[next_track_id]["raw_vx"] = None
            tracks[next_track_id]["raw_vy"] = None

            next_track_id += 1

    return {
        track_id: track
        for track_id, track in tracks.items()
        if track["missed_frames"] <= MAX_MISSED_FRAMES
    }


def process_recording(folder, direction):
    frame_dir = ROOT / folder
    output_dir = OUTPUT_ROOT / folder
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(
        path
        for path in frame_dir.glob("frame_*.png")
        if path.stem.replace("frame_", "").replace(".", "", 1).isdigit()
    )

    player_tracks = {}
    obstacle_tracks = {}

    player_track_id = 1
    frame_summaries = []

    for frame_index, path in enumerate(paths):
        timestamp = float(
            path.stem.replace("frame_", "")
        )

        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)

        player_detections = detect_player_candidates(path)
        obstacle_detections = detect_obstacles(path)

        if not player_tracks:
            if player_detections:
                candidate = min(
                    player_detections,
                    key=lambda item: abs(item["x"] - 319.5),
                )

                player_tracks[player_track_id] = create_track(
                    player_track_id,
                    candidate,
                    timestamp,
                )

                player_tracks[player_track_id]["raw_vx"] = None
                player_tracks[player_track_id]["raw_vy"] = None

        else:
            player_tracks = associate_tracks(
                player_tracks,
                player_detections,
                timestamp,
                player_association_cost,
                allow_new_tracks=False,
            )

        obstacle_tracks = associate_tracks(
            obstacle_tracks,
            obstacle_detections,
            timestamp,
            association_cost,
        )

        player = player_tracks.get(player_track_id)

        if player is not None and frame_index in (10, 15, 20, 23):
            print(
                f"\n  PLAYER | "
                f"x={player['x']:.1f} "
                f"y={player['y']:.1f} "
                f"raw_vx={player.get('raw_vx')} "
                f"raw_vy={player.get('raw_vy')} "
                f"ema_vx={player.get('vx')} "
                f"missed={player['missed_frames']}"
            )

            for obstacle_id, obstacle in obstacle_tracks.items():
                print(
                    f"  OBS {obstacle_id} | "
                    f"x={obstacle['x']:.1f} "
                    f"y={obstacle['y']:.1f} "
                    f"vx={obstacle.get('vx')} "
                    f"vy={obstacle.get('vy')} "
                    f"missed={obstacle['missed_frames']} "
                    f"size={obstacle['width']}x{obstacle['height']}"
                )

        if player is not None and player["missed_frames"] == 0:
            player_box = make_box(
                player,
                PLAYER_WIDTH,
                PLAYER_HEIGHT,
            )

            draw_box(draw, player_box, "cyan", 3)

            velocity_modes = {
                "raw": (
                    player.get("raw_vx"),
                    player.get("raw_vy"),
                ),
                "ema": (
                    player["vx"],
                    player["vy"],
                ),
            }

            for track_id, obstacle in obstacle_tracks.items():
                if obstacle["velocity_samples"] < 1:
                    continue

                if obstacle["missed_frames"] > 0:
                    continue

                obstacle_box = make_box(obstacle)

                draw_box(draw, obstacle_box, "red")

                obstacle_velocity = make_velocity(
                    obstacle["vx"],
                    obstacle["vy"],
                )

                for mode, (player_vx, player_vy) in velocity_modes.items():
                    if player_vx is None or player_vy is None:
                        continue

                    player_velocity = make_velocity(
                        player_vx,
                        player_vy,
                    )

                    collision_time = estimate_collision_time(
                        player_box,
                        player_velocity,
                        obstacle_box,
                        obstacle_velocity,
                        horizon=PREDICTION_HORIZON,
                    )

                    if collision_time is None:
                        continue

                    predicted_player = {
                        **player_box,
                        "x": player_box["x"] + player_vx * collision_time,
                        "y": player_box["y"] + player_vy * collision_time,
                    }

                    predicted_obstacle = {
                        **obstacle_box,
                        "x": obstacle_box["x"] + obstacle["vx"] * collision_time,
                        "y": obstacle_box["y"] + obstacle["vy"] * collision_time,
                    }

                    color = "yellow" if mode == "raw" else "magenta"

                    draw_box(
                        draw,
                        predicted_player,
                        color,
                        2,
                    )

                    draw_box(
                        draw,
                        predicted_obstacle,
                        color,
                        2,
                    )

                    frame_summaries.append({
                        "time": timestamp,
                        "obstacle_id": track_id,
                        "mode": mode,
                        "collision_time": collision_time,
                    })

                    print(
                        f"{timestamp:.2f}s | "
                        f"obstacle={track_id} | "
                        f"{mode} | "
                        f"collision in {collision_time:.3f}s"
                    )

        output_path = (
            output_dir / f"frame_{frame_index:02d}.png"
        )
        image.save(output_path)

        print(
            f"Frame {frame_index:02d} | "
            f"t={timestamp:.2f}s | "
            f"players={len(player_detections)} | "
            f"obstacles={len(obstacle_detections)} | "
            f"player_tracks={len(player_tracks)} | "
            f"obstacle_tracks={len(obstacle_tracks)}"
        )

    print(f"\nSaved visualization: {output_dir}")

    return frame_summaries


def main():
    for folder, direction in [
        ("right", "ArrowLeft"),
        ("left", "ArrowRight"),
    ]:
        print("\n" + "=" * 65)
        print(f"{direction} | {folder}")
        print("=" * 65)

        process_recording(folder, direction)


if __name__ == "__main__":
    main()
