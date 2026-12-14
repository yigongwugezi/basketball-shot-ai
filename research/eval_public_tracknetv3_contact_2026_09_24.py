"""Score frozen official TrackNetV3 on first rally of four public matches."""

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


def score(frames, truth, preds, name, width, height):
    c = Counter()
    for frame in frames:
        if frame not in truth or frame >= len(preds):
            continue
        gt = truth[frame]
        pred = preds[frame]
        visible = int(gt["Visibility"]) == 1
        reported = int(pred["Visibility"]) == 1 if name == "TrackNetV3" else pred["x"] is not None
        c["labeled_frames"] += 1
        c["gt_position_available"] += visible
        c["reported"] += reported
        c["reported_without_gt_position"] += reported and not visible
        if reported and visible:
            x = float(pred["X"]) if name == "TrackNetV3" else pred["x"] * width / 1920
            y = float(pred["Y"]) if name == "TrackNetV3" else pred["y"] * height / 1080
            error = math.hypot(x - float(gt["X"]), y - float(gt["Y"]))
            c["correct_10px"] += error <= 10
            c["correct_20px"] += error <= 20
    return dict(c)


result = {
    "protocol": "Official TrackNetV3 released checkpoints with InpaintNet, --batch_size 4 --large_video; first lexicographic rally of each of four previously observed public matches; compare only human-labeled frames, 10px in original video resolution; exploratory, no threshold tuning",
    "note": "Visibility=0 means no usable released position; an output there is not automatically a physically false detection.",
    "matches": {},
}
for domain, match, stem in MATCHES:
    with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
        prefix = f"{domain}/{match}"
        gt = {int(row["Frame"]): row for row in rows(archive, f"{prefix}/ball_trajectory/{stem}_ball.csv")}
        hits = [int(row["frame"]) for row in rows(archive, f"{prefix}/player_hit/{stem}.mp4_player_hit.csv")
                if int(row["player_hit"]) > 0]
    v3_path = ROOT / "tracknetv3_eval" / match / f"{stem}_ball.csv"
    v3 = list(csv.DictReader(v3_path.open(newline="", encoding="utf-8-sig")))
    assert all(int(row["Frame"]) == index for index, row in enumerate(v3))
    bt = json.loads((ROOT / "video_qa" / domain / match / f"{stem}_balltrack.json").read_text())["predictions"]
    capture_meta = json.loads((HERE / "public_badminton_hit_video_alignment_2026-09-24.json").read_text())
    video = f"{prefix}/rally_video/{stem}.mp4"
    width, height = next(x["resolution"] for group in capture_meta.values() for x in group if x["video"] == video)
    result["matches"][match] = {
        "rally": stem,
        "video_frames_tracknetv3": len(v3),
        "human_ball_label_frames": len(gt),
        "human_hit_frames": len(hits),
        "all_labeled": {
            "TrackNetV3": score(sorted(gt), gt, v3, "TrackNetV3", width, height),
            "BallTrack": score(sorted(gt), gt, bt, "BallTrack", width, height),
        },
        "hit_frames": {
            "TrackNetV3": score(hits, gt, v3, "TrackNetV3", width, height),
            "BallTrack": score(hits, gt, bt, "BallTrack", width, height),
        },
    }
OUT = HERE / "public_tracknetv3_contact_pilot_2026-09-24.json"
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
