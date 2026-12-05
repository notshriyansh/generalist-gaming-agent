
from pathlib import Path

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

FRAME_INTERVAL = 0.2
FRAME_COUNT = 11
START_TIME = 17.0


def run_experiment():
    tracks = {}
    next_track_id = 1

    for frame_index in range(FRAME_COUNT):
        path = FRAME_DIR / f"frame_{frame_index:02d}.png"
        timestamp = START_TIME + frame_index * FRAME_INTERVAL

        if not path.exists():
            raise FileNotFoundError(
                f"Missing frame: {path}"
            )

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

        print(
            f"Frame {frame_index:02d} "
            f"t={timestamp:.1f}s "
            f"detections={len(detections)} "
            f"tracks={len(tracks)}"
        )

    print("\n=== SELF-CALIBRATED TRACK SUMMARY ===")

    for track_id, track in sorted(tracks.items()):
        if track["observations"] < 2:
            continue

        print(
            f"Track {track_id}: "
            f"observations={track['observations']}, "
            f"velocity_samples={track['velocity_samples']}, "
            f"position=({track['x']:.1f}, {track['y']:.1f}), "
            f"velocity=({track['vx']:.1f}, {track['vy']:.1f}) px/s, "
            f"missed={track['missed_frames']}"
        )

    return tracks


if __name__ == "__main__":
    run_experiment()
