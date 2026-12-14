"""Audit the frozen public DeepSport instants archive and its arena holdout."""

import json
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


ARCHIVE = Path(r"local/data/public_data/downloads/deepsport/deepsport-v8.zip")
OUTPUT = Path(__file__).parent / "DEEPSPORT_INITIAL_GT_AUDIT_2026-09-21.json"
HELDOUT = {"KS-FR-CAEN", "KS-FR-LIMOGES", "KS-FR-ROANNE"}


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())
        records = json.loads(archive.read("deepsport_dataset_dataset.json"))
        counts = Counter()
        arenas = {}
        for record in records:
            ball = [annotation for annotation in record["annotations"] if annotation["type"] == "ball"]
            if len(ball) != 1 or record["num_cameras"] != 2 or ball[0]["image"] not in (0, 1):
                raise ValueError("unexpected camera/ball annotation cardinality")
            camera = ball[0]["image"] + 1
            stem = f"{record['arena_label']}/{record['game_id']}/camcourt{camera}_{record['timestamp']}"
            required = {stem + suffix for suffix in (".json", "_0.png", "_40.png")}
            if not required <= names:
                raise ValueError(f"missing paired image or calibration: {stem}")
            view = json.loads(archive.read(stem + ".json"))
            calibration = view["calibration"]
            point, _ = cv2.projectPoints(
                np.asarray(ball[0]["center"], dtype=np.float64).reshape(1, 1, 3),
                np.asarray(calibration["R"], dtype=np.float64).reshape(3, 3),
                np.asarray(calibration["T"], dtype=np.float64),
                np.asarray(calibration["KK"], dtype=np.float64).reshape(3, 3),
                np.asarray(calibration["kc"], dtype=np.float64),
            )
            x, y = point.reshape(2)
            inside = 0 <= x < calibration["img_width"] and 0 <= y < calibration["img_height"]
            split = "test" if record["arena_label"] in HELDOUT else "development"
            counts[(split, "instants")] += 1
            counts[(split, "visible" if ball[0]["visible"] else "invisible")] += 1
            counts[(split, "projected_inside" if inside else "projected_outside")] += 1
            arena = arenas.setdefault(record["arena_label"], {"instants": 0, "visible": 0,
                                                          "projected_inside": 0, "games": set()})
            arena["instants"] += 1
            arena["visible"] += int(ball[0]["visible"])
            arena["projected_inside"] += int(inside)
            arena["games"].add(record["game_id"])
    result = {
        "archive": str(ARCHIVE),
        "records": len(records),
        "heldout_arenas_from_author_protocol": sorted(HELDOUT),
        "counts": {f"{split}_{metric}": number for (split, metric), number in sorted(counts.items())},
        "arenas": {name: {**{key: value for key, value in row.items() if key != "games"},
                          "games": sorted(row["games"])} for name, row in sorted(arenas.items())},
        "projection": "cv2.projectPoints with published R, T, KK, kc and ball center; on annotated camera",
        "scoring_frame": "not yet frozen; raw pair has timestamp_0 and timestamp_1=timestamp_0+40ms",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
