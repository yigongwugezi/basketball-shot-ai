"""Audit the temporal meaning of PadelTracker100 shot CSV labels."""

import csv
import io
import json
import zipfile
from collections import Counter

from audit_padeltracker100 import ZIP, frame_number


SOURCES = ("2022_BCN_FinalF_1", "2022_BCN_FinalM_1")


def audit(archive, source):
    name = f"{source}_shots.csv"
    rows = sorted(
        (frame_number(row["file_name"]), int(row["has_shot"]), row["category"])
        for row in csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig")), delimiter=";")
    )
    frames = [frame for frame, _, _ in rows]
    assert len(frames) == len(set(frames)), f"duplicate shot rows: {name}"
    runs = []
    current = []
    for frame, label, category in rows:
        if label == 1:
            if current and frame != current[-1][0] + 1:
                runs.append(current)
                current = []
            current.append((frame, category))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    lengths = sorted(len(run) for run in runs)
    categories = Counter(category for _, label, category in rows if label == 1)
    def percentile(p):
        return lengths[int((len(lengths) - 1) * p)]
    return {
        "csv_rows": len(rows), "frame_min": min(frames), "frame_max": max(frames),
        "missing_frames_within_range": max(frames) - min(frames) + 1 - len(frames),
        "positive_rows": sum(label for _, label, _ in rows),
        "positive_runs": len(runs),
        "run_lengths_frames": {"min": lengths[0], "p25": percentile(.25),
                               "median": percentile(.5), "p75": percentile(.75),
                               "p90": percentile(.9), "p95": percentile(.95),
                               "max": lengths[-1]},
        "runs_with_multiple_categories": sum(
            len({category for _, category in run}) > 1 for run in runs
        ),
        "positive_category_rows": dict(categories),
    }


if __name__ == "__main__":
    with zipfile.ZipFile(ZIP) as archive:
        print(json.dumps({source: audit(archive, source) for source in SOURCES}, indent=2))
