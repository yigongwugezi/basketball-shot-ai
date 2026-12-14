"""Audit the published 233-point basketball ballistic evaluation set."""

import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


ARCHIVE = Path(r"local/data/public_data/downloads/deepsport/ballistic-raw-sequences-v4.zip")
OUTPUT = Path(__file__).parent / "DEEPSPORT_BALLISTIC_GT_AUDIT_2026-09-21.json"


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())
        records = json.loads(archive.read("raw-basketball-sequences-dataset.json"))
        by_source = defaultdict(lambda: {"timestamps": [], "visibility": Counter(), "projected_inside": 0})
        context_timestamp_mismatches = []
        for record in records:
            balls = [annotation for annotation in record["annotations"] if annotation["type"] == "ball"]
            if len(balls) != 1 or record["num_cameras"] != 2 or balls[0]["image"] not in (0, 1):
                raise ValueError("unexpected ball/camera cardinality")
            ball = balls[0]
            camera = ball["image"] + 1
            stem = f"{record['arena_label']}/{record['game_id']}/camcourt{camera}_{record['timestamp']}"
            if not {stem + suffix for suffix in (".json", "_0.png", "_40.png")} <= names:
                raise ValueError(f"missing image or calibration: {stem}")
            view = json.loads(archive.read(stem + ".json"))
            if view["timestamp"] != record["timestamp"] or view["sequence_timestamps"][:1] != [record["timestamp"]]:
                raise ValueError(f"label image timestamp does not align: {stem}")
            if view["sequence_timestamps"] != [record["timestamp"], record["timestamp"] + 40]:
                context_timestamp_mismatches.append({"view": stem, "timestamps": view["sequence_timestamps"]})
            calib = view["calibration"]
            projected, _ = cv2.projectPoints(
                np.asarray(ball["center"], dtype=np.float64).reshape(1, 1, 3),
                np.asarray(calib["R"], dtype=np.float64).reshape(3, 3),
                np.asarray(calib["T"], dtype=np.float64),
                np.asarray(calib["KK"], dtype=np.float64).reshape(3, 3),
                np.asarray(calib["kc"], dtype=np.float64),
            )
            x, y = projected.reshape(2)
            source = f"{record['arena_label']}/{record['game_id']}"
            row = by_source[source]
            row["timestamps"].append(record["timestamp"])
            row["visibility"][str(ball.get("visible"))] += 1
            row["projected_inside"] += int(0 <= x < calib["img_width"] and 0 <= y < calib["img_height"])
        source_results = {}
        for source, row in sorted(by_source.items()):
            times = sorted(row["timestamps"])
            gaps = Counter(right - left for left, right in zip(times, times[1:]))
            source_results[source] = {"instants": len(times), "visibility": dict(row["visibility"]),
                                      "projected_inside": row["projected_inside"],
                                      "timestamp_range_ms": [times[0], times[-1]],
                                      "inter_instant_gaps_ms": dict(sorted(gaps.items()))}
    result = {
        "archive": str(ARCHIVE),
        "annotated_instants": len(records),
        "sources": source_results,
        "strict_visible_count": sum(row["visibility"].get("True", 0) for row in source_results.values()),
        "visibility_unknown_count": sum(row["visibility"].get("None", 0) for row in source_results.values()),
        "explicit_invisible_count": sum(row["visibility"].get("False", 0) for row in source_results.values()),
        "trajectory_ids_released": False,
        "context_timestamp_mismatches": context_timestamp_mismatches,
        "label_frame_candidate": "published *_0.png at record timestamp; *_40.png provides context without separate ball GT",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
