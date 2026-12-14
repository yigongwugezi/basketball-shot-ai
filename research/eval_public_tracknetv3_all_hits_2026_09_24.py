"""Paired raw-vs-inpaint official TrackNetV3 audit on all public hit-labeled rallies."""

import csv
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
OUT = Path(__file__).with_name("public_tracknetv3_all_hits_2026-09-24.json")
FIRST_FOUR = {("match_china2", "singles0"), ("match_yewtee", "singles0"),
              ("match_china", "doubles0"), ("match_clementi", "doubles0")}


def archive_rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def good(pred, truth):
    return (truth["Visibility"] == "1" and pred["Visibility"] == "1"
            and math.hypot(float(pred["X"]) - float(truth["X"]),
                           float(pred["Y"]) - float(truth["Y"])) <= 10)


def evaluate(frames, truth, raw, full):
    counts = Counter()
    for frame in frames:
        if frame not in truth or frame >= min(len(raw), len(full)):
            counts["excluded_unaligned"] += 1
            continue
        assert int(raw[frame]["Frame"]) == frame and int(full[frame]["Frame"]) == frame
        target = truth[frame]
        a, b = raw[frame], full[frame]
        available = target["Visibility"] == "1"
        ar, br = a["Visibility"] == "1", b["Visibility"] == "1"
        ac, bc = good(a, target), good(b, target)
        counts["labeled"] += 1
        counts["gt_position_available"] += available
        counts["raw_report"] += ar
        counts["full_report"] += br
        counts["raw_report_no_gt"] += ar and not available
        counts["full_report_no_gt"] += br and not available
        counts["raw_correct10"] += ac
        counts["full_correct10"] += bc
        counts["both_correct10"] += ac and bc
        counts["full_only_correct10"] += bc and not ac
        counts["raw_only_correct10"] += ac and not bc
        counts["full_only_report"] += br and not ar
        counts["full_only_report_no_gt"] += br and not ar and not available
    return counts


result = {
    "protocol": "Official released TrackNetV3 TrackNet_best.pt, with and without official InpaintNet_best.pt; full-video inference with --large_video --batch_size 4 except first raw china2 no-large; all 18 public kwyoke hit-labeled rallies; 10px original coordinates; score only human-labeled frames; match is independent unit; observed source exploratory",
    "note": "Visibility=0 means no published usable ball point, not proof a model report is physically false.",
    "clips": {},
    "matches": {},
}
match_counts = defaultdict(lambda: {"all": Counter(), "hits": Counter()})
for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(ROOT / f"{domain}.zip") as archive:
        names = set(archive.namelist())
        for hit_path in sorted(n for n in names if "/player_hit/" in n and n.endswith(".csv")):
            prefix, filename = hit_path.split("/player_hit/")
            match = prefix.split("/")[1]
            stem = filename.removesuffix(".mp4_player_hit.csv")
            hits = [int(row["frame"]) for row in archive_rows(archive, hit_path)
                    if int(row["player_hit"]) > 0]
            if not hits:
                continue
            truth = {int(row["Frame"]): row for row in archive_rows(
                archive, f"{prefix}/ball_trajectory/{stem}_ball.csv")}
            full_path = ROOT / "tracknetv3_eval" / match / f"{stem}_ball.csv"
            raw_path = ((ROOT / "tracknetv3_raw_eval" / match / f"{stem}_ball.csv")
                        if (match, stem) in FIRST_FOUR else
                        (ROOT / "tracknetv3_eval" / match / f"{stem}_raw_ball.csv"))
            full = list(csv.DictReader(full_path.open(newline="", encoding="utf-8-sig")))
            raw = list(csv.DictReader(raw_path.open(newline="", encoding="utf-8-sig")))
            all_counts = evaluate(sorted(truth), truth, raw, full)
            hit_counts = evaluate(hits, truth, raw, full)
            result["clips"][f"{prefix}/{stem}"] = {
                "video_frames_raw": len(raw), "video_frames_full": len(full),
                "all": dict(all_counts), "hits": dict(hit_counts),
            }
            match_counts[match]["all"].update(all_counts)
            match_counts[match]["hits"].update(hit_counts)

assert len(result["clips"]) == 18
result["matches"] = {match: {key: dict(counts) for key, counts in values.items()}
                     for match, values in sorted(match_counts.items())}
result["total"] = {key: dict(sum((values[key] for values in match_counts.values()), Counter()))
                   for key in ("all", "hits")}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result["total"], ensure_ascii=False, indent=2))
