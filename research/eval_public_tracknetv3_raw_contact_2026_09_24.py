"""Score the official TrackNetV3 tracker with InpaintNet disabled."""

import csv
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
HERE = Path(__file__).parent
MATCHES = [
    ("am_singles", "match_china2", "singles0"),
    ("am_singles", "match_yewtee", "singles0"),
    ("am_doubles", "match_china", "doubles0"),
    ("am_doubles", "match_clementi", "doubles0"),
]


def rows(archive, path):
    return list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))


def score(frames, gt, prediction):
    c = Counter()
    for frame in frames:
        if frame not in gt or frame >= len(prediction):
            continue
        truth = gt[frame]
        pred = prediction[frame]
        available = int(truth["Visibility"]) == 1
        report = int(pred["Visibility"]) == 1
        c["labeled_frames"] += 1
        c["gt_position_available"] += available
        c["reported"] += report
        c["reported_without_gt_position"] += report and not available
        if report and available:
            error = math.hypot(float(pred["X"]) - float(truth["X"]),
                               float(pred["Y"]) - float(truth["Y"]))
            c["correct_10px"] += error <= 10
            c["correct_20px"] += error <= 20
    return dict(c)


result = {
    "protocol": "Same four first rallies as official InpaintNet pilot; released TrackNetV3 TrackNet_best.pt only, --batch_size 4; no InpaintNet; original-resolution 10px; previously observed public matches exploratory",
    "matches": {},
}
for domain, match, stem in MATCHES:
    with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
        prefix = f"{domain}/{match}"
        gt = {int(row["Frame"]): row for row in rows(archive, f"{prefix}/ball_trajectory/{stem}_ball.csv")}
        hits = [int(row["frame"]) for row in rows(archive, f"{prefix}/player_hit/{stem}.mp4_player_hit.csv")
                if int(row["player_hit"]) > 0]
    path = ROOT / "tracknetv3_raw_eval" / match / f"{stem}_ball.csv"
    pred = list(csv.DictReader(path.open(newline="", encoding="utf-8-sig")))
    # Official raw output can repeat/shift the final seven padded rows; all human labels end earlier.
    assert all(int(pred[frame]["Frame"]) == frame for frame in gt)
    result["matches"][match] = {
        "rally": stem,
        "all_labeled": score(sorted(gt), gt, pred),
        "hit_frames": score(hits, gt, pred),
    }

OUT = HERE / "public_tracknetv3_raw_contact_pilot_2026-09-24.json"
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
