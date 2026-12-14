"""Audit public BlurBall game22 midpoint/endpoint labels and fixed predictions."""

import csv
import io
import json
import math
import statistics
import zipfile
from pathlib import Path


DATA = Path(r"local/research/BLURBALL_AUDIT_20261004")
PRED = Path(r"local/research/BLURBALL_OFFICIAL_20261005")
OUTPUT = PRED / "game22_dual_label_audit.json"


def read_csv(archive, name):
    with archive.open(name) as f:
        return {int(row["Frame"]): row for row in csv.DictReader(io.StringIO(f.read().decode("utf-8-sig")))}


def evaluate(rows, predictions):
    counts = {k: 0 for k in ("tp", "tn", "fp1", "fp2", "fn")}
    for frame, row in rows.items():
        prediction = predictions[frame]
        visible = int(row["Visibility"]) != 0
        if not visible:
            kind = "fp2" if prediction["visible"] else "tn"
        elif not prediction["visible"]:
            kind = "fn"
        else:
            distance = math.dist((prediction["x"], prediction["y"]),
                                 (float(row["X"]), float(row["Y"])))
            kind = "tp" if distance < 4 else "fp1"
        counts[kind] += 1
    tp = counts["tp"]
    return {"counts": counts, "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    left, right = int(index), min(int(index) + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (index - left)


def main():
    result = {"source": "public BlurBall game22 midpoint/endpoint CSVs; saved official eval step=3 predictions", "clips": {}}
    with zipfile.ZipFile(DATA / "all_csv_midpoint_annotations.zip") as midzip, \
         zipfile.ZipFile(DATA / "all_csv_endpoint_annotations.zip") as endzip:
        all_distances = []
        all_counts = {label: {k: 0 for k in ("tp", "tn", "fp1", "fp2", "fn")}
                      for label in ("midpoint", "endpoint")}
        for clip in range(1, 11):
            suffix = f"{clip:03d}"
            mid = read_csv(midzip, f"all_csv_annotations/22_csv_{suffix}.csv")
            end = read_csv(endzip, f"all_csv_endpoint_annotations/22_endpoint_csv_{suffix}.csv")
            saved = json.loads((PRED / f"game22_{suffix}_midpoint_eval_step3.json").read_text())
            predictions = {int(row["frame"]): row for row in saved["predictions"]}
            assert set(mid) == set(end)
            assert set(predictions) <= set(mid)
            rows = {"midpoint": {f: mid[f] for f in predictions},
                    "endpoint": {f: end[f] for f in predictions}}
            mismatched_visibility = sum(mid[f]["Visibility"] != end[f]["Visibility"] for f in predictions)
            mismatched_motion = sum(
                abs(float(mid[f][key]) - float(end[f][key])) > 1e-6
                for f in predictions for key in ("theta", "l")
            )
            distances = [math.dist((float(mid[f]["X"]), float(mid[f]["Y"])),
                                   (float(end[f]["X"]), float(end[f]["Y"])))
                         for f in predictions if int(mid[f]["Visibility"]) and int(end[f]["Visibility"])]
            all_distances.extend(distances)
            scores = {label: evaluate(data, predictions) for label, data in rows.items()}
            for label, score in scores.items():
                for key, count in score["counts"].items():
                    all_counts[label][key] += count
            assert all(scores["midpoint"]["counts"][key] == saved["strict_4px"][key]
                       for key in ("tp", "tn", "fp1", "fp2", "fn"))
            result["clips"][suffix] = {
                "frames": len(predictions), "paired_visible_frames": len(distances),
                "visibility_mismatches": mismatched_visibility,
                "theta_or_length_mismatches": mismatched_motion,
                "label_distance_median_px": statistics.median(distances),
                "label_distance_p90_px": percentile(distances, 0.9),
                "fraction_distance_ge_4": sum(d >= 4 for d in distances) / len(distances),
                "scores": scores,
            }
    result["pooled"] = {"paired_visible_frames": len(all_distances),
                        "label_distance_p50_px": percentile(all_distances, 0.5),
                        "label_distance_p90_px": percentile(all_distances, 0.9),
                        "label_distance_p99_px": percentile(all_distances, 0.99),
                        "fraction_distance_ge_4": sum(d >= 4 for d in all_distances) / len(all_distances),
                        "fraction_distance_ge_8": sum(d >= 8 for d in all_distances) / len(all_distances),
                        "fraction_distance_ge_12": sum(d >= 12 for d in all_distances) / len(all_distances),
                        "scores": {label: {"counts": counts,
                                           "f1": 2 * counts["tp"] / (2 * counts["tp"] + counts["fp1"] + counts["fp2"] + counts["fn"])}
                                   for label, counts in all_counts.items()}}
    OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["pooled"], indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
