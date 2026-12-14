"""Exploratory cross-object sparse-anchor correction probe on frozen TAG V2 videos."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


STRIDE = 30
DIAGONAL = float(np.hypot(1280, 720))


def load_video(data_root: Path, probe_root: Path, item: dict, split: str) -> list[dict]:
    video_id = item["video_id"]
    predictions = [json.loads(line) for line in (probe_root / f"{video_id}_mask.jsonl").read_text().splitlines()]
    points = np.load(data_root / "Points" / f"{video_id}.npz")
    trajectories = points["trajs_2d"]
    visibles = points["visibs"].astype(bool)
    if len(predictions) != len(trajectories):
        raise RuntimeError(f"{video_id}: {len(predictions)} predictions != {len(trajectories)} point frames")
    gt = [trajectories[f, 0].astype(float) if visibles[f, 0] else None for f in range(len(trajectories))]
    pseudo = []
    for row in predictions:
        box = row["predicted_mask_box_xyxy"]
        pseudo.append(None if box is None else np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]))
    offset = int(hashlib.sha256(f"tag-anchor-v1|{video_id}".encode()).hexdigest()[:8], 16) % STRIDE
    support = [f for f in range(offset, len(gt), STRIDE) if gt[f] is not None and pseudo[f] is not None]
    if len(support) < 2:
        return []
    residuals = np.stack([gt[f] - pseudo[f] for f in support])
    sf = np.asarray(support)
    rows = []
    for f in range(support[0] + 1, support[-1]):
        if f in support or gt[f] is None or pseudo[f] is None:
            continue
        k = int(np.searchsorted(sf, f))
        li, ri = k - 1, k
        left_f, right_f = int(sf[li]), int(sf[ri])
        left_r, right_r = residuals[li], residuals[ri]
        corr = np.array([np.interp(f, sf, residuals[:, j]) for j in range(2)])
        raw_e = float(np.linalg.norm(pseudo[f] - gt[f]))
        corr_e = float(np.linalg.norm(pseudo[f] + corr - gt[f]))
        before = pseudo[f - 1] if pseudo[f - 1] is not None else pseudo[f]
        after = pseudo[f + 1] if pseudo[f + 1] is not None else pseudo[f]
        velocity = pseudo[f] - before
        acceleration = after - 2 * pseudo[f] + before
        denom = np.linalg.norm(left_r) * np.linalg.norm(right_r)
        cosine = float(np.dot(left_r, right_r) / denom) if denom else 0.0
        prediction = predictions[f]
        features = [
            np.linalg.norm(corr) / DIAGONAL,
            (f - left_f) / STRIDE,
            (right_f - f) / STRIDE,
            (right_f - left_f) / STRIDE,
            np.linalg.norm(left_r) / DIAGONAL,
            np.linalg.norm(right_r) / DIAGONAL,
            np.linalg.norm(left_r - right_r) / DIAGONAL,
            cosine,
            np.linalg.norm(velocity) / DIAGONAL,
            np.linalg.norm(acceleration) / DIAGONAL,
            float(prediction["object_probability"]),
            float(prediction["predicted_area_fraction"]),
        ]
        rows.append({
            "video_id": video_id, "source": item["source"], "split": split,
            "features": features, "raw": raw_e, "corr": corr_e,
            "label": int(corr_e < raw_e),
        })
    return rows


def summarize(rows: list[dict], key: str) -> dict:
    by_video = defaultdict(lambda: [[], [], [], []])
    for row in rows:
        by_video[row["video_id"]][0].append(row["raw"])
        by_video[row["video_id"]][1].append(row["corr"])
        by_video[row["video_id"]][2].append(row[key])
        by_video[row["video_id"]][3].append(min(row["raw"], row["corr"]))
    means = [[float(np.mean(group[i])) for group in by_video.values()] for i in range(4)]
    return {
        "samples": len(rows), "videos": len(by_video),
        "raw_video_macro_px": float(np.mean(means[0])),
        "always_correct_video_macro_px": float(np.mean(means[1])),
        "router_video_macro_px": float(np.mean(means[2])),
        "oracle_video_macro_px": float(np.mean(means[3])),
        "router_improvement_vs_raw": 1 - float(np.mean(means[2])) / float(np.mean(means[0])),
        "always_correct_improvement_vs_raw": 1 - float(np.mean(means[1])) / float(np.mean(means[0])),
    }


def fit_choose(train: list[dict], test: list[dict], key: str) -> None:
    model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, l2_regularization=1, random_state=42)
    model.fit(np.asarray([r["features"] for r in train]), np.asarray([r["label"] for r in train]))
    choices = model.predict(np.asarray([r["features"] for r in test]))
    for row, use_correction in zip(test, choices):
        row[key] = row["corr"] if use_correction else row["raw"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--probe-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    rows = []
    for split, items in selection["selected"].items():
        for item in items:
            rows.extend(load_video(args.data_root, args.probe_root, item, split))
    train = [r for r in rows if r["split"] == "train"]
    calibration = [r for r in rows if r["split"] == "calibration"]
    test = [r for r in rows if r["split"] == "test"]
    fit_choose(train, calibration, "router")
    calibration_result = summarize(calibration, "router")
    fit_choose(train, test, "router")
    result = {"overall": summarize(test, "router"), "by_source": {}}
    for source in sorted({r["source"] for r in test}):
        result["by_source"][source] = summarize([r for r in test if r["source"] == source], "router")
    loso = {}
    for source in sorted({r["source"] for r in test}):
        source_train = [r for r in train if r["source"] != source]
        source_test = [r for r in test if r["source"] == source]
        fit_choose(source_train, source_test, "loso")
        loso[source] = summarize(source_test, "loso")
    output = {
        "protocol": "TAG_ANCHOR_SWITCHING_EXPLORATORY_V1; correction task frozen after ClaimTrack outputs were observed",
        "train_rows": len(train), "calibration_rows": len(calibration), "test_rows": len(test),
        "calibration": calibration_result, "test": result, "leave_one_source_out": loso,
    }
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
