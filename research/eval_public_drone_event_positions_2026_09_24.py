"""Cross-view stress test on two paired public drone badminton rallies."""

import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2


ROOT = Path(r"local/data/public_data/downloads/drone_study_pair_audit_20260924")
OUT = Path(__file__).with_name("public_drone_event_positions_2026-09-24.json")
CASES = (("BD12_Rally1/1.csv", "BD12_Rally1_1280"),
         ("BD55_Rally1_1.csv", "BD55_Rally1_1280"))


def decoded_count(path):
    cap = cv2.VideoCapture(str(path))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    return count


result = {"protocol": "Two public study clips; compare only status=1/2 rows with published shuttle coordinates; original 4K video decoded in order, rescaled to 1280x720 for frozen models; V3 coordinates times 3, BallTrack 1920-grid coordinates times 2; exact CSV frame; 20px threshold in original 4K pixels; no independent visibility labels",
          "clips": {}, "total": {}}
total = Counter()
for label, stem in CASES:
    original = ROOT / ("BD12_Rally1/1.mp4" if stem.startswith("BD12") else "BD55_Rally1_1.mp4")
    resized = ROOT / "resized" / f"{stem}.mp4"
    count = decoded_count(original)
    assert decoded_count(resized) == count
    truth = list(csv.DictReader((ROOT / label).open(newline="", encoding="utf-8-sig")))
    raw = list(csv.DictReader((ROOT / "v3_eval" / f"{stem}_raw_ball.csv").open(newline="", encoding="utf-8-sig")))
    full = list(csv.DictReader((ROOT / "v3_eval" / f"{stem}_ball.csv").open(newline="", encoding="utf-8-sig")))
    balltrack = json.loads((ROOT / f"{stem}_balltrack.json").read_text())["predictions"]
    assert len(raw) == len(full) == len(balltrack) == count
    events = []
    for row in truth:
        if int(row["status"]) not in (1, 2):
            continue
        frame = int(row["frame"])
        assert 0 <= frame < count and int(raw[frame]["Frame"]) == int(full[frame]["Frame"]) == frame
        gt = float(row["shuttle_x"]), float(row["shuttle_y"])
        assert gt[0] >= 0 and gt[1] >= 0
        distances = {}
        for name, prediction, scale in (("raw_v3", raw[frame], 3), ("full_v3", full[frame], 3)):
            distances[name] = (math.hypot(float(prediction["X"]) * scale - gt[0],
                                          float(prediction["Y"]) * scale - gt[1])
                               if prediction["Visibility"] == "1" else None)
        bt = balltrack[frame]
        distances["balltrack"] = (math.hypot(bt["x"] * 2 - gt[0], bt["y"] * 2 - gt[1])
                                  if bt["x"] is not None else None)
        events.append({"frame": frame, "status": int(row["status"]), "gt": gt,
                       "distance_px_4k": {key: round(value, 2) if value is not None else None
                                          for key, value in distances.items()}})
        total["events"] += 1
        total[f"status_{row['status']}"] += 1
        for name, value in distances.items():
            total[f"{name}_report"] += value is not None
            total[f"{name}_correct20"] += value is not None and value <= 20
    result["clips"][stem] = {"decoded_original_frames": count, "csv_rows": len(truth),
                             "events": events}
result["total"] = dict(total)
OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result["total"], indent=2))
