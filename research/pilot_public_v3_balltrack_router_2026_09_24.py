"""Exploratory match-held-out choice among two frozen public ball trackers."""

import csv
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
HERE = Path(__file__).parent
OUT = HERE / "public_v3_balltrack_router_2026-09-24.json"
QA = json.loads((HERE / "public_badminton_hit_video_alignment_2026-09-24.json").read_text())
RESOLUTION = {row["video"]: row["resolution"] for group in QA.values() for row in group}


def archive_rows(archive, path):
    return list(csv.DictReader(io.StringIO(archive.read(path).decode("utf-8-sig"))))


records = []
for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
        for hit_path in sorted(p for p in archive.namelist() if "/player_hit/" in p and p.endswith(".csv")):
            prefix, filename = hit_path.split("/player_hit/")
            match = prefix.split("/")[1]
            stem = filename.removesuffix(".mp4_player_hit.csv")
            hits = {int(row["frame"]) for row in archive_rows(archive, hit_path)
                    if int(row["player_hit"]) > 0}
            if not hits:
                continue
            truth = {int(row["Frame"]): row for row in archive_rows(
                archive, f"{prefix}/ball_trajectory/{stem}_ball.csv")}
            raw_path = ROOT / "tracknetv3_raw_eval" / match / f"{stem}_ball.csv"
            if not raw_path.exists():
                raw_path = ROOT / "tracknetv3_eval" / match / f"{stem}_raw_ball.csv"
            raw = list(csv.DictReader(raw_path.open(newline="", encoding="utf-8-sig")))
            balltrack = json.loads((ROOT / "video_qa" / prefix / f"{stem}_balltrack.json").read_text())["predictions"]
            width, height = RESOLUTION[f"{prefix}/rally_video/{stem}.mp4"]
            for frame, gt in sorted(truth.items()):
                assert frame < min(len(raw), len(balltrack)) and int(raw[frame]["Frame"]) == frame
                a, b = raw[frame], balltrack[frame]
                v3 = (float(a["X"]), float(a["Y"])) if a["Visibility"] == "1" else None
                bt = (b["x"] * width / 1920, b["y"] * height / 1080) if b["x"] is not None else None
                disagreement = min(math.hypot(v3[0] - bt[0], v3[1] - bt[1]) / 50, 5) if v3 and bt else 5
                for source, point in (("v3", v3), ("bt", bt)):
                    if point is None:
                        continue
                    correct = gt["Visibility"] == "1" and math.hypot(
                        point[0] - float(gt["X"]), point[1] - float(gt["Y"])) <= 10
                    records.append({"match": match, "clip": stem, "frame": frame, "hit": frame in hits,
                                    "source": source, "correct": bool(correct),
                                    "features": [source == "v3", float(b["heatmap_max"]),
                                                 v3 is not None and bt is not None, disagreement]})


def fit_score(train, test):
    x = np.asarray([row["features"] for row in train], dtype=float)
    y = np.asarray([row["correct"] for row in train], dtype=float)
    mean, scale = x.mean(0), x.std(0).clip(min=1e-6)
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    sizes = Counter(row["match"] for row in train)
    weight = np.asarray([1 / sizes[row["match"]] for row in train])
    penalty = np.diag([0, .01, .01, .01, .01])
    coefficients = np.linalg.solve(design.T @ (design * weight[:, None]) + penalty,
                                   design.T @ (y * weight))
    z = np.asarray([row["features"] for row in test], dtype=float)
    return np.column_stack([np.ones(len(z)), (z - mean) / scale]) @ coefficients


matches = sorted({row["match"] for row in records})
assert len(matches) == 4
result = {"protocol": "Four observed public kwyoke matches; train weighted ridge correctness score on all labeled frames of other three matches, score held-out hit frames, two frozen candidate sources; one report maximum per hit; report counts matched separately to raw V3 and BallTrack; exploratory, not unseen-source confirmation",
          "matches": {}}
for heldout in matches:
    train = [row for row in records if row["match"] != heldout]
    test = [row for row in records if row["match"] == heldout and row["hit"]]
    scores = fit_score(train, test)
    by_frame = defaultdict(list)
    for row, score in zip(test, scores):
        by_frame[(row["clip"], row["frame"])].append((float(score), row))
    chosen = [max(candidates, key=lambda item: (item[0], item[1]["source"] == "v3"))
              for candidates in by_frame.values()]
    chosen.sort(key=lambda item: (-item[0], item[1]["clip"], item[1]["frame"]))
    heatmap = [max(candidates, key=lambda item: item[1]["source"] == "v3")[1]
               for candidates in by_frame.values()]
    heatmap.sort(key=lambda row: (-row["features"][1], row["clip"], row["frame"]))
    baselines = {source: [row for row in test if row["source"] == source] for source in ("v3", "bt")}
    report = {"union_candidates_frames": len(chosen),
              "union_oracle_correct": sum(any(row["correct"] for _, row in candidates)
                                          for candidates in by_frame.values()),
              "chosen_source_counts": dict(Counter(row["source"] for _, row in chosen)),
              "at_baseline_report_count": {}}
    for source, baseline in baselines.items():
        k = len(baseline)
        selected = chosen[:k]
        report["at_baseline_report_count"][source] = {
            "reports": k,
            "baseline_correct": sum(row["correct"] for row in baseline),
            "router_correct": sum(row["correct"] for _, row in selected),
            "heatmap_correct": sum(row["correct"] for row in heatmap[:k]),
        }
    result["matches"][heldout] = report
result["total"] = {
    source: {"reports": sum(result["matches"][match]["at_baseline_report_count"][source]["reports"]
                            for match in matches),
             "baseline_correct": sum(result["matches"][match]["at_baseline_report_count"][source]["baseline_correct"]
                                     for match in matches),
             "router_correct": sum(result["matches"][match]["at_baseline_report_count"][source]["router_correct"]
                                   for match in matches),
             "heatmap_correct": sum(result["matches"][match]["at_baseline_report_count"][source]["heatmap_correct"]
                                    for match in matches)}
    for source in ("v3", "bt")
}
OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
