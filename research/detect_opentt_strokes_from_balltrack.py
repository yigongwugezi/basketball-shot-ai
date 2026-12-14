"""Fixed train-calibrated ball-reversal stroke baseline; no test labels read."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dense_ball_json")
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trace-output", required=True)
    args = parser.parse_args()
    rows = json.loads(Path(args.dense_ball_json).read_text(encoding="utf-8"))["predictions"]
    candidates = []
    for frame in range(4, len(rows) - 4):
        left, center, right = (rows[frame - 4]["x"], rows[frame]["x"], rows[frame + 4]["x"])
        if left is None or center is None or right is None:
            continue
        if not (center <= 650 or center >= 1260):
            continue
        before, after = center - left, right - center
        if before * after >= 0 or min(abs(before), abs(after)) < 16:
            continue
        candidates.append({"frame": frame, "side": "left" if center < 960 else "right",
                           "x": center, "score": min(abs(before), abs(after))})
    selected = []
    for row in sorted(candidates, key=lambda candidate: (-candidate["score"], candidate["frame"])):
        if all(abs(row["frame"] - prior["frame"]) > 20 for prior in selected):
            selected.append(row)
    selected.sort(key=lambda row: row["frame"])
    names = [f"test_{index}" for index in range(1, 8)]
    if args.source not in names:
        raise ValueError("source must be a published test video")
    predictions = {name: [] for name in names}
    predictions[args.source] = [{"frame": row["frame"], "side": row["side"]} for row in selected]
    Path(args.output).write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
    Path(args.trace_output).write_text(json.dumps({"source": args.source,
        "protocol": "x reversal over +/-4 frames, min displacement 16px, x<=650 or x>=1260, NMS 20 frames",
        "candidates": candidates, "selected": selected}, indent=2) + "\n", encoding="utf-8")
    print("source", args.source, "candidates", len(candidates), "selected", len(selected))


if __name__ == "__main__":
    main()
