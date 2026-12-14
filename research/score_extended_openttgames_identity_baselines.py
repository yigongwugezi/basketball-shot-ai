"""Frozen oracle-hit-time actor baselines for Extended OpenTTGames."""

import argparse
import collections
import json
from pathlib import Path


PREFIXES = ("left_forehand_", "left_backhand_", "right_forehand_", "right_backhand_")


def side(label):
    return label.split("_", 1)[0]


def nearest_ball(ball, target, radius=5):
    candidates = [frame for frame in range(target - radius, target + radius + 1) if frame in ball]
    if not candidates:
        return None
    frame = min(candidates, key=lambda x: (abs(x - target), x))
    return ball[frame]


def evaluate(root, split):
    rows = {}
    for event_file in sorted((root / "game_data" / split).glob("*.json")):
        name = event_file.stem
        ball_name = name.replace("game_", "train_") if split == "train" else name
        events = json.loads(event_file.read_text(encoding="utf-8"))
        ball_raw = json.loads((root / "ball_data" / split / f"{ball_name}.json").read_text(encoding="utf-8"))
        ball = {int(frame): point for frame, point in ball_raw.items()
                if point["x"] >= 0 and point["y"] >= 0}
        strokes = sorted((int(frame), label) for frame, label in events.items() if label.startswith(PREFIXES))
        counts = collections.Counter()
        next_side = None
        for frame, label in strokes:
            truth = side(label)
            counts["strokes"] += 1
            counts[f"truth_{truth}"] += 1
            if "_serve" in label:
                next_side = "right" if truth == "left" else "left"
            elif next_side is not None:
                counts["alternation_eligible"] += 1
                counts["alternation_correct"] += next_side == truth
                next_side = "right" if next_side == "left" else "left"
            for offset in (0, -30, 30, -60, 60):
                point = nearest_ball(ball, frame + offset)
                if point is None:
                    continue
                key = f"ball_x_offset_{offset}"
                counts[f"{key}_covered"] += 1
                prediction = "left" if point["x"] < 960 else "right"
                counts[f"{key}_correct"] += prediction == truth
        rows[name] = dict(counts)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.repo) / "data" / "raw"
    rows = {split: evaluate(root, split) for split in ("train", "test")}
    result = {"protocol": "known true stroke frame; ball x<960 predicts left; nearest valid point within 5 frames; no threshold fitting",
              "rows": rows}
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for split, videos in rows.items():
        counts = sum((collections.Counter(row) for row in videos.values()), collections.Counter())
        macro = lambda a, b: sum(row.get(a, 0) / row[b] for row in videos.values() if row.get(b, 0)) / sum(bool(row.get(b, 0)) for row in videos.values())
        print(split, "strokes", counts["strokes"], "right-prior", counts["truth_right"] / counts["strokes"],
              "ball-covered", counts["ball_x_offset_0_covered"],
              "ball-accuracy", counts["ball_x_offset_0_correct"] / counts["ball_x_offset_0_covered"],
              "ball-source-macro", macro("ball_x_offset_0_correct", "ball_x_offset_0_covered"),
              "alternation", counts["alternation_correct"], "/", counts["alternation_eligible"])


if __name__ == "__main__":
    main()
