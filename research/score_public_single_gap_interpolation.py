"""Fixed one-frame linear gap-fill baseline on two public BlurBall games."""

import csv
import json
import math
import zipfile
from collections import Counter
from io import StringIO
from pathlib import Path


PRED = Path(r"local/data/experiments/RACKETVISION_BALLTRACK_OFFICIAL_PROBE_20261004/blurball")
LABEL_ZIP = Path(r"local/research/BLURBALL_AUDIT_20261004/all_csv_midpoint_annotations.zip")
OUTPUT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/single_gap_interpolation.json")


def score(labels, points, tolerance):
    counts = Counter()
    for gt, point in zip(labels, points):
        if not int(gt["Visibility"]):
            kind = "tn" if point is None else "fp2"
        elif point is None:
            kind = "fn"
        else:
            kind = "tp" if math.dist(point, (float(gt["X"]), float(gt["Y"]))) < tolerance else "fp1"
        counts[kind] += 1
    tp = counts["tp"]
    return {"counts": dict(counts), "f1": 2 * tp / (2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"])}


def main():
    report = {"protocol": "Fixed one-frame average of two adjacent published BallTrack points at every missing frame, no GT gate", "games": {}}
    with zipfile.ZipFile(LABEL_ZIP) as archive:
        for game in (22, 23):
            labels = list(csv.DictReader(StringIO(archive.read(f"all_csv_annotations/{game}_csv_001.csv").decode("utf-8-sig"))))
            with (PRED / f"game{game}_001_balltrack_aligned.csv").open(newline="", encoding="utf-8") as handle:
                predictions = list(csv.DictReader(handle))
            assert len(labels) == len(predictions)
            assert all(int(gt["Frame"]) == int(pred["Frame"]) == i for i, (gt, pred) in enumerate(zip(labels, predictions)))
            original = [(float(row["X"]), float(row["Y"])) if int(row["Visibility"]) else None for row in predictions]
            repaired = original.copy()
            filled = []
            for i in range(1, len(original) - 1):
                if original[i] is None and original[i - 1] is not None and original[i + 1] is not None:
                    a, b = original[i - 1], original[i + 1]
                    repaired[i] = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                    filled.append({"frame": i, "neighbor_distance": math.dist(a, b),
                                   "gt_visible": bool(int(labels[i]["Visibility"])),
                                   "error": math.dist(repaired[i], (float(labels[i]["X"]), float(labels[i]["Y"])))
                                   if int(labels[i]["Visibility"]) else None})
            report["games"][str(game)] = {"frames": len(labels), "filled": filled,
                                           "official_4px": score(labels, original, 4),
                                           "interpolated_4px": score(labels, repaired, 4),
                                           "official_8px": score(labels, original, 8),
                                           "interpolated_8px": score(labels, repaired, 8)}
            print(game, len(filled), report["games"][str(game)]["official_4px"]["f1"],
                  report["games"][str(game)]["interpolated_4px"]["f1"], flush=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
