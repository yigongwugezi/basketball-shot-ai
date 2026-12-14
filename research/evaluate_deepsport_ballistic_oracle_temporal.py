"""Parameter-free oracle-endpoint ball-gap baselines on public ballistic labels."""

import hashlib
import json
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ARCHIVE = Path(r"local/data/public_data/downloads/deepsport/ballistic-raw-sequences-v4.zip")
ARCHIVE_SHA = "abedbe9a3cd16a172e2659e4dc08994c849764aa29b74b99a0ecc9e1c3a00cdb"
OUTPUT = Path(__file__).with_name("DEEPSPORT_BALLISTIC_ORACLE_TEMPORAL_SCORE_2026-09-21.json")
MAX_GAP_MS = 160


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * q
    lower, upper = math.floor(index), math.ceil(index)
    return values[lower] * (upper - index) + values[upper] * (index - lower) if lower != upper else values[lower]


def summary(rows):
    errors_2d = [r["error_2d_px"] for r in rows]
    errors_3d = [r["error_3d_published_units"] for r in rows]
    return {"n": len(rows),
            "median_2d_px": statistics.median(errors_2d) if rows else None,
            "p90_2d_px": percentile(errors_2d, .9),
            "mean_2d_px": statistics.mean(errors_2d) if rows else None,
            "within_10px": sum(v <= 10 for v in errors_2d),
            "within_20px": sum(v <= 20 for v in errors_2d),
            "within_40px": sum(v <= 40 for v in errors_2d),
            "median_3d_published_units": statistics.median(errors_3d) if rows else None,
            "p90_3d_published_units": percentile(errors_3d, .9)}


def projected(point, calib):
    xy, _ = cv2.projectPoints(
        np.asarray(point, dtype=np.float64).reshape(1, 1, 3),
        np.asarray(calib["R"], dtype=np.float64).reshape(3, 3),
        np.asarray(calib["T"], dtype=np.float64),
        np.asarray(calib["KK"], dtype=np.float64).reshape(3, 3),
        np.asarray(calib["kc"], dtype=np.float64))
    return xy.reshape(2)


def fit_polynomial(anchors, target_time, degree):
    times = np.asarray([(r["timestamp"] - target_time) / 1000 for r in anchors], dtype=float)
    values = np.asarray([r["center"] for r in anchors], dtype=float)
    return np.asarray([np.polynomial.polynomial.polyval(0, np.polynomial.polynomial.polyfit(
        times, values[:, dim], degree)) for dim in range(3)])


def valid_chain(rows):
    return (all(r["visible"] is True for r in rows)
            and all(0 < b["timestamp"] - a["timestamp"] <= MAX_GAP_MS
                    for a, b in zip(rows, rows[1:])))


def record_score(source, center, method, point, condition):
    true = center["center"]
    xy = projected(point, center["calibration"])
    gt_xy = projected(true, center["calibration"])
    return {"source": source, "timestamp": center["timestamp"], "condition": condition,
            "method": method, "target_camera": center["camera"],
            "error_2d_px": float(np.linalg.norm(xy - gt_xy)),
            "error_3d_published_units": float(np.linalg.norm(np.asarray(point) - true))}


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
            view = json.loads(archive.read(stem + ".json"))
            if view["timestamp"] != record["timestamp"]:
                raise ValueError(f"camera timestamp mismatch: {stem}")
            source = f"{record['arena_label']}/{record['game_id']}"
            grouped[source].append({"timestamp": record["timestamp"],
                                    "center": np.asarray(ball["center"], dtype=float),
                                    "visible": ball["visible"], "camera": camera,
                                    "calibration": view["calibration"]})

    details = []
    eligibility = {}
    for source, rows in sorted(grouped.items()):
        rows.sort(key=lambda r: r["timestamp"])
        n_two = n_four = 0
        for i in range(1, len(rows) - 1):
            left, target, right = rows[i-1:i+2]
            if not valid_chain((left, target, right)):
                continue
            n_two += 1
            alpha = (target["timestamp"] - left["timestamp"]) / (right["timestamp"] - left["timestamp"])
            predictions = {
                "left_hold": left["center"],
                "nearest_endpoint": (left if alpha <= .5 else right)["center"],
                "linear": (1-alpha) * left["center"] + alpha * right["center"],
            }
            for method, point in predictions.items():
                details.append(record_score(source, target, method, point, "two_endpoint"))
            if i < 2 or i + 2 >= len(rows) or not valid_chain(rows[i-2:i+3]):
                continue
            n_four += 1
            before, after = rows[i-2], rows[i+2]
            four = (before, left, right, after)
            causal_velocity = left["center"] + (left["center"] - before["center"]) * (
                (target["timestamp"] - left["timestamp"]) / (left["timestamp"] - before["timestamp"]))
            predictions.update({
                "causal_velocity": causal_velocity,
                "three_anchor_quadratic": fit_polynomial((before, left, right), target["timestamp"], 2),
                "four_anchor_cubic": fit_polynomial(four, target["timestamp"], 3),
            })
            for method, point in predictions.items():
                details.append(record_score(source, target, method, point, "four_anchor_common"))
        eligibility[source] = {"published_instants": len(rows), "two_endpoint_windows": n_two,
                               "four_anchor_common_windows": n_four}

    scores = {}
    for condition in ("two_endpoint", "four_anchor_common"):
        methods = sorted({r["method"] for r in details if r["condition"] == condition})
        scores[condition] = {}
        for method in methods:
            selected = [r for r in details if r["condition"] == condition and r["method"] == method]
            per_source = {source: summary([r for r in selected if r["source"] == source])
                          for source in sorted(grouped)}
            scores[condition][method] = {"pooled": summary(selected), "per_source": per_source,
                                         "source_macro_within_10px": statistics.mean(
                                             v["within_10px"] / v["n"] for v in per_source.values() if v["n"])}
    result = {"protocol": {
        "target": "withheld visible middle ball 3D center, projected on its annotated camera",
        "source": "two games kept separate; no learned parameters or source-tuned constants",
        "eligibility": "same game, consecutive 40-160 ms annotated timestamps; every window ball.visible true",
        "trajectory_id_limit": "paper trajectory IDs absent; short timestamp adjacency is a proxy",
        "two_endpoint": "immediate visible left/right oracle 3D centers; target center hidden from estimators",
        "four_anchor_common": "same target plus one further visible instant on each side; all methods rescored on common denominator",
        "interpretation": "oracle ball-gap interpolation, not visual detection, tracking, release, or actor identity",
        "label_limit": "published 3D GT itself was ballistic-fit refined; polynomial advantage may reflect annotation pipeline",
        "max_adjacent_gap_ms": MAX_GAP_MS},
              "archive": str(ARCHIVE), "archive_sha256": ARCHIVE_SHA,
              "eligibility": eligibility, "scores": scores, "details": details}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"eligibility": eligibility, "scores": scores}, indent=2))


if __name__ == "__main__":
    main()
