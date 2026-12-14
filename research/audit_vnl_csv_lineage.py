"""Trace both published VNL test annotation JSONs to archive source CSVs."""

import collections
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from inspect_vnl_zip import RangeReader, URL

ROOT = Path(__file__).parent
SPLITS = {
    name: json.loads((ROOT / f"vnl_public_{name}.json").read_text(encoding="utf-8"))
    for name in ("train", "val", "test")
}
ALL = {
    row["video"]: row
    for row in json.loads((ROOT / "vnl_public_all.json").read_text(encoding="utf-8"))
}
LABELS = ("serve", "receive", "set", "spike", "block", "score")


def event_triplets_from_csv(content):
    rows = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    result = []
    for row in rows:
        for label in LABELS:
            frame = float(row[label])
            x, y = float(row[label + "_x"]), float(row[label + "_y"])
            if frame > 0 or x != 0 or y != 0:
                result.append((int(frame), label, x, y))
    return result


def event_triplets_from_json(row, divisor):
    return [
        (event["frame"], event["label"], event["xy"][0] * divisor, event["xy"][1] * divisor)
        for event in row["events"]
    ]


def count_matches(left, right, pixel_tolerance):
    """Maximum same-frame/class matches with location tolerance."""
    if not left or not right:
        return 0
    cost = np.full((len(left), len(right)), 1e6)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if a[:2] == b[:2]:
                cost[i, j] = ((a[2] - b[2]) ** 2 + (a[3] - b[3]) ** 2) ** 0.5
    i, j = linear_sum_assignment(cost)
    return int(np.sum(cost[i, j] <= pixel_tolerance))


report = {"source": URL, "clips": [], "summary": {}}
csv_canonical = {split: [] for split in SPLITS}
with zipfile.ZipFile(RangeReader(URL)) as archive:
    for split, records in SPLITS.items():
        for i, row in enumerate(records, 1):
            name = f"vnl_1.5/labels_csv/{row['video']}.csv"
            blob = archive.read(name)
            csv_events = event_triplets_from_csv(blob)
            csv_canonical[split].append({
                "video": row["video"],
                "num_frames": row["num_frames"],
                "num_events": len(csv_events),
                "events": [
                    {"frame": frame, "label": label, "xy": [x / 224, y / 224]}
                    for frame, label, x, y in csv_events
                ],
            })
            item = {
                "split": split,
                "video": row["video"],
                "csv_sha256": hashlib.sha256(blob).hexdigest(),
                "csv_events": len(csv_events),
                "split_events": len(row["events"]),
                "all_events": len(ALL[row["video"]]["events"]),
                "csv_classes": dict(collections.Counter(e[1] for e in csv_events)),
                "split_classes": dict(collections.Counter(e["label"] for e in row["events"])),
                "all_classes": dict(collections.Counter(e["label"] for e in ALL[row["video"]]["events"])),
                "matched_split_frame_class": sum(
                    (collections.Counter(e[:2] for e in csv_events)
                     & collections.Counter((e["frame"], e["label"]) for e in row["events"])).values()
                ),
                "matched_all_frame_class": sum(
                    (collections.Counter(e[:2] for e in csv_events)
                     & collections.Counter((e["frame"], e["label"]) for e in ALL[row["video"]]["events"])).values()
                ),
                "matched_split_frame_class_px05": count_matches(
                    csv_events, event_triplets_from_json(row, 224), 0.5
                ),
                "matched_split_frame_class_px6": count_matches(
                    csv_events, event_triplets_from_json(row, 224), 6
                ),
                "matched_all_frame_class_px05": count_matches(
                    csv_events, event_triplets_from_json(ALL[row["video"]], 224), 0.5
                ),
                "matched_all_frame_class_px6": count_matches(
                    csv_events, event_triplets_from_json(ALL[row["video"]], 224), 6
                ),
            }
            report["clips"].append(item)
            if i % 100 == 0 or i == len(records):
                print("checked", split, i, "/", len(records), flush=True)

for split in SPLITS:
    rows = [r for r in report["clips"] if r["split"] == split]
    report["summary"][split] = {
        "clips": len(rows),
        "csv_events": sum(r["csv_events"] for r in rows),
        "split_events": sum(r["split_events"] for r in rows),
        "all_events": sum(r["all_events"] for r in rows),
        "csv_classes": dict(sum((collections.Counter(r["csv_classes"]) for r in rows), collections.Counter())),
        "matched_split_frame_class": sum(r["matched_split_frame_class"] for r in rows),
        "matched_all_frame_class": sum(r["matched_all_frame_class"] for r in rows),
        "matched_split_frame_class_px05": sum(r["matched_split_frame_class_px05"] for r in rows),
        "matched_split_frame_class_px6": sum(r["matched_split_frame_class_px6"] for r in rows),
        "matched_all_frame_class_px05": sum(r["matched_all_frame_class_px05"] for r in rows),
        "matched_all_frame_class_px6": sum(r["matched_all_frame_class_px6"] for r in rows),
        "clips_exact_split": sum(
            r["csv_events"] == r["split_events"] == r["matched_split_frame_class_px05"]
            for r in rows
        ),
        "clips_exact_all": sum(
            r["csv_events"] == r["all_events"] == r["matched_all_frame_class_px05"]
            for r in rows
        ),
    }
out = ROOT / "vnl_public_csv_lineage_2026-09-27.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
for split, records in csv_canonical.items():
    (ROOT / f"vnl_public_csv_{split}.json").write_text(
        json.dumps(records, ensure_ascii=False), encoding="utf-8"
    )
print(report["summary"])
print("saved", out)
