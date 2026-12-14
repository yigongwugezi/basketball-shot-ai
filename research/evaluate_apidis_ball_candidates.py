"""Zero-training ball candidate selectors on the pinned APIDIS 3D release."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(r"local/data/public_data/source_repos/apidis_balltracking")
GT = ROOT / "data/apidis_ball_gt/apidis.gt"
DET = ROOT / "data/apidis_ball_det/apidis.det"
OUTPUT = Path(__file__).with_name("APIDIS_BALL_TRACK_SCORE_2026-09-21.json")
HASHES = {
    GT: "6e56569f3c6625a8375f2d215a806e0ce7ed3d0715b08366264d98eb02fd0cc7",
    DET: "4acd28a47544bbdcf5cb7a178692347b70f908be1adfe9766c4eaa0e6fed0f29",
}
DISTANCES_MM = (250, 500, 1000)


def read_records(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    declared = int(lines[0])
    rows = [line.split() for line in lines[1:]]
    if len(rows) != declared or any(len(row) != 6 for row in rows):
        raise ValueError(f"invalid record count/width: {path}")
    return [{"frame": int(row[0]), "xyz": [float(x) for x in row[1:4]],
             "confidence": float(row[4]), "state": int(row[5])} for row in rows]


def select(detections):
    """Predictions use detector candidates only; GT is not passed in."""
    highest, continuity = {}, {}
    last_frame, last_xyz = None, None
    for frame in range(1, 1001):
        options = detections.get(frame, [])
        highest[frame] = max(options, key=lambda row: row["confidence"], default=None)
        if not options:
            continuity[frame] = None
            continue
        if last_xyz is not None and frame - last_frame <= 5:
            gap = frame - last_frame
            chosen = max(options, key=lambda row: row["confidence"]
                         - .0005 * math.dist(row["xyz"], last_xyz) / gap)
        else:
            chosen = highest[frame]
        continuity[frame] = chosen
        last_frame, last_xyz = frame, chosen["xyz"]
    return {"max_confidence": highest, "causal_continuity": continuity}


def main():
    for path, expected in HASHES.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"source file changed: {path}")
    gt_rows, det_rows = read_records(GT), read_records(DET)
    if len(gt_rows) != 1000 or [row["frame"] for row in gt_rows] != list(range(1, 1001)):
        raise ValueError("GT frame sequence changed")
    if len(det_rows) != 1176 or any(row["state"] != 0 for row in det_rows):
        raise ValueError("detector denominator/format changed")
    detections = defaultdict(list)
    for row in det_rows:
        if not (1 <= row["frame"] <= 1000):
            raise ValueError("detection frame outside GT")
        detections[row["frame"]].append(row)
    preds = select(detections)
    rows = []
    for gt in gt_rows:
        frame = gt["frame"]
        candidate_errors = [math.dist(gt["xyz"], row["xyz"]) for row in detections[frame]]
        rows.append({"frame": frame, "gt_state": gt["state"], "candidate_count": len(candidate_errors),
                     "oracle_candidate_distance_mm": min(candidate_errors, default=None),
                     "selected_distance_mm": {name: math.dist(gt["xyz"], prediction[frame]["xyz"])
                                              if prediction[frame] is not None else None
                                              for name, prediction in preds.items()},
                     "selected_xyz": {name: prediction[frame]["xyz"] if prediction[frame] is not None else None
                                      for name, prediction in preds.items()}})
    def summarize(subset, method):
        distances = [row["oracle_candidate_distance_mm"] if method == "oracle_candidate"
                     else row["selected_distance_mm"][method] for row in subset]
        return {"frames": len(subset), "candidate_frames": sum(d is not None for d in distances),
                **{f"within_{threshold}mm": sum(d is not None and d <= threshold for d in distances)
                   for threshold in DISTANCES_MM}}
    methods = ("max_confidence", "causal_continuity", "oracle_candidate")
    transitions = [(rows[i-1], rows[i]) for i in range(1, len(rows))
                   if rows[i-1]["gt_state"] != rows[i]["gt_state"]]
    transition_scores = {}
    for method in methods:
        def distance(row):
            return row["oracle_candidate_distance_mm"] if method == "oracle_candidate" else row["selected_distance_mm"][method]
        transition_scores[method] = {
            "transitions": len(transitions),
            "both_sides_within_500mm": sum(all(distance(row) is not None and distance(row) <= 500 for row in pair)
                                             for pair in transitions),
        }
    result = {
        "protocol": {"source_commit": "85712466177baa139d22905ef498e5ceb3acaa91",
                     "gt_sha256": HASHES[GT], "detection_sha256": HASHES[DET],
                     "units": "3D millimeters", "primary_distance_mm": 500,
                     "continuity_penalty_per_mm": .0005, "continuity_memory_frames": 5,
                     "no_training": True, "single_game_development_diagnostic": True},
        "state_counts": dict(Counter(row["gt_state"] for row in rows)),
        "overall": {method: summarize(rows, method) for method in methods},
        "by_state": {str(state): {method: summarize([row for row in rows if row["gt_state"] == state], method)
                                  for method in methods} for state in sorted({row["gt_state"] for row in rows})},
        "transition_types": {f"{a}->{b}": n for (a, b), n in
                             Counter((left["gt_state"], right["gt_state"]) for left, right in transitions).items()},
        "transition_scores": transition_scores,
        "frames": rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": result["overall"], "transition_scores": transition_scores}, indent=2))


if __name__ == "__main__":
    main()
