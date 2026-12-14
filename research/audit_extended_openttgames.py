"""Audit hand-labeled OpenTTGames strokes against original ball points."""

import argparse
import collections
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--output", required=True)
    parser.add_argument("--video-metadata")
    args = parser.parse_args()
    root = Path(args.repo) / "data" / "raw"
    video_metadata = json.loads(Path(args.video_metadata).read_text()) if args.video_metadata else {}
    per_video = {}
    all_labels = collections.Counter()
    for split in ("train", "test"):
        for game_file in sorted((root / "game_data" / split).glob("*.json")):
            video = game_file.stem
            ball_name = video.replace("game_", "train_") if split == "train" else video
            ball_file = root / "ball_data" / split / f"{ball_name}.json"
            events = json.loads(game_file.read_text(encoding="utf-8"))
            balls = json.loads(ball_file.read_text(encoding="utf-8"))
            labels = collections.Counter(events.values())
            all_labels.update(labels)
            strokes = {int(frame): label for frame, label in events.items()
                       if label.startswith(("left_forehand_", "left_backhand_", "right_forehand_", "right_backhand_"))}
            ball_frames = {int(frame) for frame, point in balls.items()
                           if point["x"] >= 0 and point["y"] >= 0}
            near = {str(radius): sum(any(frame + shift in ball_frames for shift in range(-radius, radius + 1))
                                     for frame in strokes) for radius in (0, 1, 3, 5, 10)}
            video_frames = video_metadata.get(video, {}).get("frames")
            per_video[video] = {
                "split": split,
                "event_json_sha256": hashlib.sha256(game_file.read_bytes()).hexdigest(),
                "ball_json_sha256": hashlib.sha256(ball_file.read_bytes()).hexdigest(),
                "events": len(events),
                "strokes": len(strokes),
                "left_strokes": sum(label.startswith("left_") for label in strokes.values()),
                "right_strokes": sum(label.startswith("right_") for label in strokes.values()),
                "ball_points": len(balls),
                "valid_ball_points": len(ball_frames),
                "invalid_ball_sentinels": len(balls) - len(ball_frames),
                "ball_at_stroke_within_frames": near,
                "malformed_stroke_candidates": {str(frame): label for frame, label in events.items()
                                                if ("forehand" in label or "backhand" in label)
                                                and not label.startswith(("left_forehand_", "left_backhand_", "right_forehand_", "right_backhand_"))},
                "event_frames_out_of_video": sum(int(frame) >= video_frames for frame in events) if video_frames else None,
                "stroke_frames_out_of_video": sum(frame >= video_frames for frame in strokes) if video_frames else None,
                "ball_frames_out_of_video": sum(int(frame) >= video_frames for frame in balls) if video_frames else None,
                "event_frame_range": [min(map(int, events)), max(map(int, events))],
                "ball_frame_range": [min(ball_frames), max(ball_frames)],
            }
    out = {
        "repo_commit": "36471a76b969a0340df59258a813bf8214e68e7c",
        "per_video": per_video,
        "all_labels": dict(sorted(all_labels.items())),
        "total_events": sum(v["events"] for v in per_video.values()),
        "total_strokes": sum(v["strokes"] for v in per_video.values()),
        "total_ball_points": sum(v["ball_points"] for v in per_video.values()),
    }
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for split in ("train", "test"):
        videos = [v for v in per_video.values() if v["split"] == split]
        print(split, "videos", len(videos), "strokes", sum(v["strokes"] for v in videos),
              "ball points", sum(v["ball_points"] for v in videos),
              "at stroke", sum(v["ball_at_stroke_within_frames"]["0"] for v in videos),
              "within 5", sum(v["ball_at_stroke_within_frames"]["5"] for v in videos))


if __name__ == "__main__":
    main()
