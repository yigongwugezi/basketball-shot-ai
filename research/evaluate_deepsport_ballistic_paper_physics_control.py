"""Post-score fixed paper-gravity controls for oracle endpoint interpolation."""

import hashlib
import json
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_deepsport_ballistic_oracle_temporal import (
    ARCHIVE, ARCHIVE_SHA, MAX_GAP_MS, record_score, summary, valid_chain,
)


OUTPUT = Path(__file__).with_name("DEEPSPORT_BALLISTIC_PAPER_PHYSICS_CONTROL_2026-09-21.json")
GRAVITY_COORD_UNITS_PER_S2 = 981.0  # 9.81 m/s^2 if published 3D coordinates are centimeters.


def main():
    digest = hashlib.sha256()
    with ARCHIVE.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA:
        raise ValueError("archive hash changed")
    grouped = defaultdict(list)
    with zipfile.ZipFile(ARCHIVE) as archive:
        records = json.loads(archive.read("raw-basketball-sequences-dataset.json"))
        for record in records:
            ball = next(a for a in record["annotations"] if a["type"] == "ball")
            camera = ball["image"] + 1
            stem = f"{record['arena_label']}/{record['game_id']}/camcourt{camera}_{record['timestamp']}"
            source = f"{record['arena_label']}/{record['game_id']}"
            grouped[source].append({"timestamp": record["timestamp"],
                                    "center": np.asarray(ball["center"], dtype=float),
                                    "visible": ball["visible"], "camera": camera,
                                    "calibration": json.loads(archive.read(stem + ".json"))["calibration"]})
    details = []
    for source, rows in sorted(grouped.items()):
        rows.sort(key=lambda r: r["timestamp"])
        for left, target, right in zip(rows, rows[1:], rows[2:]):
            if not valid_chain((left, target, right)):
                continue
            before = (target["timestamp"] - left["timestamp"]) / 1000
            after = (right["timestamp"] - target["timestamp"]) / 1000
            alpha = before / (before + after)
            linear = (1-alpha) * left["center"] + alpha * right["center"]
            for name, sign in (("z_plus_g", 1), ("z_minus_g", -1)):
                point = linear.copy()
                point[2] += sign * .5 * GRAVITY_COORD_UNITS_PER_S2 * before * after
                details.append(record_score(source, target, name, point, "two_endpoint"))
    scores = {}
    for name in ("z_plus_g", "z_minus_g"):
        selected = [r for r in details if r["method"] == name]
        per_source = {source: summary([r for r in selected if r["source"] == source])
                      for source in sorted(grouped)}
        scores[name] = {"pooled": summary(selected), "per_source": per_source,
                        "source_macro_within_10px": statistics.mean(
                            s["within_10px"] / s["n"] for s in per_source.values() if s["n"])}
    result = {"protocol": {
        "role": "post-primary-score physics/annotation-process control; no model selection",
        "paper_model": "vertical quadratic acceleration magnitude g=9.81 m/s^2",
        "coordinate_assumption": "published position units assumed centimeters, inferred from author code's 23-unit basketball diameter",
        "tested_signs": "both signs because released calibration convention has negative z above court",
        "window": f"same visible two-endpoint windows; adjacent gaps <= {MAX_GAP_MS} ms",
        "formula": "time-weighted linear 3D position; z += sign * 0.5 * 981 * dt_left_seconds * dt_right_seconds",
        "circularity": "published target labels were themselves fitted using a ballistic model; near-perfect results are not independent validation"},
              "archive": str(ARCHIVE), "archive_sha256": ARCHIVE_SHA,
              "scores": scores, "details": details}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
