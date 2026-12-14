"""Count real ball labels across RacketVision training clips only."""

import csv
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from audit_racketvision import SPORTS, get


def read_csv(item):
    sport, match, rally = item
    path = f"{sport}/all/{match}/csv/{rally}_ball.csv"
    rows = list(csv.DictReader(io.StringIO(get(path))))
    return sport, match, path, rows


def audit():
    selected = []
    for sport in SPORTS:
        selected.extend((sport, match, rally) for match, rally in json.loads(get(f"{sport}/info/train.json")))
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(read_csv, selected))
    output = {}
    for sport in SPORTS:
        clips = [(match, path, rows) for s, match, path, rows in results if s == sport]
        visibility = Counter(row["Visibility"] for _, _, rows in clips for row in rows)
        gaps = Counter()
        malformed = []
        for _, path, rows in clips:
            try:
                frames = [int(row["Frame"]) for row in rows]
                if len(frames) != len(set(frames)) or frames != sorted(frames):
                    malformed.append(path)
                gaps.update(b - a for a, b in zip(frames, frames[1:]))
            except (KeyError, ValueError):
                malformed.append(path)
        output[sport] = {
            "train_clips": len(clips),
            "train_matches": len({match for match, _, _ in clips}),
            "csv_rows": sum(len(rows) for _, _, rows in clips),
            "visibility": dict(visibility),
            "clips_with_invisible_label": sum(any(row["Visibility"] == "0" for row in rows) for _, _, rows in clips),
            "label_interval_frames": dict(sorted(gaps.items(), key=lambda item: -item[1])[:8]),
            "malformed_paths": malformed,
        }
    return output


if __name__ == "__main__":
    assert list(csv.DictReader(io.StringIO("Frame,Visibility,X,Y\n1,0,0,0\n")))[0]["Visibility"] == "0"
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
