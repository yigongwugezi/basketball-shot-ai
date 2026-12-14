"""Audit one pinned SkillCorner game's release-frame tracking coverage.

This is a source-quality audit. SkillCorner events and tracks share one
computer-vision pipeline and are not independent ground truth.
"""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


SOURCE_COMMIT = "4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--game-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    event_path = args.source_dir / f"{args.game_id}_dynamic_events.json"
    track_path = args.source_dir / f"{args.game_id}_tracking_data.jsonl.gz"
    events = json.loads(event_path.read_text(encoding="utf-8"))
    shots = events["shots"]
    release_counts = Counter(shot["startFrame"] for shot in shots)
    release = set(release_counts)
    requested = {frame + offset for frame in release for offset in range(-3, 4)}
    nearby = {}
    frame_count = 0
    nonempty_ball_frames = 0
    detected_ball_frames = 0
    negative_ball_pred_error_frames = 0
    with gzip.open(track_path, "rt", encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            frame = item["frameIdx"]
            frame_count += 1
            ball = item["ball"]
            nonempty_ball_frames += bool(ball)
            detected_ball_frames += bool(ball and ball.get("isDetected"))
            negative_ball_pred_error_frames += bool(ball and ball.get("predError", 0) < 0)
            if frame in requested:
                nearby[frame] = item

    counters = Counter()
    by_type = {}
    for shot in shots:
        frame = shot["startFrame"]
        kind = shot["shotType"] or "unknown"
        group = by_type.setdefault(kind, Counter())
        for target in (counters, group):
            target["shots"] += 1
            item = nearby.get(frame)
            if item is None:
                continue
            target["release_frame_found"] += 1
            ball = item["ball"]
            target["ball_present"] += bool(ball)
            target["ball_direct_detected"] += bool(ball and ball.get("isDetected"))
            players = item["homePlayers"] + item["awayPlayers"]
            shooter = next((p for p in players if p.get("playerId") == shot["shooterId"]), None)
            target["shooter_present"] += shooter is not None
            target["shooter_direct_detected"] += bool(shooter and shooter.get("isDetected"))
            target["both_direct_detected"] += bool(
                ball and ball.get("isDetected") and shooter and shooter.get("isDetected")
            )
            if all((nearby.get(frame + offset) or {}).get("ball", {}).get("isDetected") for offset in range(-3, 4)):
                target["ball_direct_all_plus_minus_3"] += 1
    result = {
        "source": "https://github.com/SkillCorner/opendata-basketball",
        "source_commit": SOURCE_COMMIT,
        "game_id": args.game_id,
        "source_sha256": {event_path.name: sha256(event_path), track_path.name: sha256(track_path)},
        "frame_count": frame_count,
        "duplicate_release_frame_count": sum(count > 1 for count in release_counts.values()),
        "shots_on_duplicate_release_frames": sum(count for count in release_counts.values() if count > 1),
        "all_frame_ball_present": nonempty_ball_frames,
        "all_frame_ball_direct_detected": detected_ball_frames,
        "all_frame_ball_negative_pred_error": negative_ball_pred_error_frames,
        "release_coverage": dict(counters),
        "release_coverage_by_shot_type": {key: dict(value) for key, value in sorted(by_type.items())},
        "interpretation": "Source-derived pseudo-label audit, not independent event or identity ground truth.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
