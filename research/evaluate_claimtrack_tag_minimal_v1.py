"""Fit and evaluate the frozen ClaimTrack TAG pilot without frame-level IID claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


TASKS = ("mask", "box", "point")
UTILITY = {"mask": 1.0, "box": 2 / 3, "point": 1 / 3, "unresolved": 0.0}


def read_rows(path: Path, task: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if task == "point":
        rows = [row for row in rows if row["obj_id"] == 0]
    return rows


def box_iou(a: list[float] | None, b: list[float] | None) -> float:
    if a is None or b is None:
        return float(a is None and b is None)
    a, b = np.asarray(a), np.asarray(b)
    low, high = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    intersection = np.maximum(high - low, 0).prod()
    areas = np.maximum(a[2:] - a[:2], 0).prod() + np.maximum(b[2:] - b[:2], 0).prod()
    union = areas - intersection
    return float(intersection / union) if union else 1.0


def load_video(data_root: Path, probe_dir: Path, video: dict, split: str) -> pd.DataFrame:
    video_id = video["video_id"]
    branch = {task: read_rows(probe_dir / f"{video_id}_{task}.jsonl", task) for task in TASKS}
    expected = video["frames"]
    if any(len(rows) != expected for rows in branch.values()):
        raise RuntimeError(f"incomplete output for {video_id}: {[len(branch[t]) for t in TASKS]}")
    points = np.load(data_root / "Points" / f"{video_id}.npz")
    gt_points, gt_visible = points["trajs_2d"], points["visibs"]
    width, height = map(float, points["size"])
    annotation_paths = sorted((data_root / "Annotations" / video_id).glob("*.png"))

    records = []
    previous = None
    for frame in range(1, expected):  # frame zero is the supplied prompt
        current = {task: branch[task][frame] for task in TASKS}
        mask_small = Image.open(annotation_paths[frame]).resize((512, 320), Image.Resampling.NEAREST)
        foreground_area = float((np.asarray(mask_small) > 0).sum())
        pred_xy = np.asarray(current["point"]["predicted_point_xy"], dtype=float)
        gt_xy = np.asarray(gt_points[frame, 0], dtype=float)
        scaled_error = np.linalg.norm((pred_xy - gt_xy) * np.array([512 / width, 320 / height]))
        visible = bool(gt_visible[frame, 0])
        point_correct = (
            scaled_error < 0.2 * np.sqrt(foreground_area)
            if visible
            else current["point"]["object_score_logit"] <= 0
        )
        record = {
            "split": split,
            "video_id": video_id,
            "source": video["source"],
            "frame_idx": frame,
            "mask_correct": current["mask"]["mask_iou"] >= 0.5,
            "box_correct": current["box"]["box_iou"] >= 0.5,
            "point_correct": bool(point_correct),
            "branch_box_agreement": box_iou(
                current["mask"]["predicted_mask_box_xyxy"], current["box"]["predicted_box_xyxy"]
            ),
        }
        for task in TASKS:
            record[f"{task}_score"] = current[task]["object_score_logit"]
            record[f"{task}_area"] = current[task]["predicted_area_fraction"]
            record[f"{task}_peak"] = current[task]["mask_logit_max"]
            for name in ("score", "area", "peak"):
                value = record[f"{task}_{name}"]
                old = previous[f"{task}_{name}"] if previous is not None else value
                record[f"{task}_{name}_delta"] = abs(value - old)
        records.append(record)
        previous = record
    return pd.DataFrame.from_records(records)


def fit_risk_models(train: pd.DataFrame, feature_mode: str) -> dict[str, object]:
    common = [
        f"{task}_{name}"
        for task in TASKS
        for name in ("score", "area", "peak", "score_delta", "area_delta", "peak_delta")
    ] + ["branch_box_agreement"]
    models = {}
    counts = train.groupby("video_id")["frame_idx"].transform("count")
    weights = 1 / counts
    for task in TASKS:
        if feature_mode == "learned":
            features = common
        elif feature_mode == "raw_score":
            features = [f"{task}_score"]
        else:
            features = [f"{task}_area"]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        model.fit(train[features], (~train[f"{task}_correct"]).astype(int), **{"logisticregression__sample_weight": weights})
        models[task] = (model, features)
    return models


def add_risks(frame: pd.DataFrame, models: dict[str, object], prefix: str) -> None:
    for task, (model, features) in models.items():
        frame[f"{prefix}_{task}_risk"] = model.predict_proba(frame[features])[:, 1]


def choose(frame: pd.DataFrame, prefix: str, threshold: float) -> np.ndarray:
    claims = np.full(len(frame), "unresolved", dtype=object)
    for task in reversed(TASKS):
        claims[frame[f"{prefix}_{task}_risk"].to_numpy() <= threshold] = task
    return claims


def summaries(frame: pd.DataFrame, claims: np.ndarray) -> pd.DataFrame:
    scored = frame[["video_id", "source"]].copy()
    scored["claim"] = claims
    scored["resolved"] = claims != "unresolved"
    scored["correct"] = [True if c == "unresolved" else bool(frame.iloc[i][f"{c}_correct"]) for i, c in enumerate(claims)]
    scored["error"] = scored["resolved"] & ~scored["correct"]
    scored["utility"] = [UTILITY[c] for c in claims]
    grouped = scored.groupby(["video_id", "source"], as_index=False).agg(
        frames=("claim", "size"),
        resolved_coverage=("resolved", "mean"),
        resolved_count=("resolved", "sum"),
        errors=("error", "sum"),
        specificity=("utility", "mean"),
        mask_fraction=("claim", lambda x: (x == "mask").mean()),
        box_fraction=("claim", lambda x: (x == "box").mean()),
        point_fraction=("claim", lambda x: (x == "point").mean()),
    )
    grouped["failure_rate"] = np.divide(
        grouped.errors,
        grouped.resolved_count,
        out=np.zeros(len(grouped), dtype=float),
        where=grouped.resolved_count.to_numpy() > 0,
    )
    return grouped


def calibrate(calibration: pd.DataFrame, prefix: str) -> float:
    values = np.concatenate([calibration[f"{prefix}_{task}_risk"].to_numpy() for task in TASKS])
    # A fixed grid avoids making runtime depend on the number of correlated frames.
    candidates = np.unique(np.concatenate(([-1.0], np.quantile(values, np.linspace(0, 1, 1001)))))
    risk = np.column_stack([calibration[f"{prefix}_{task}_risk"].to_numpy() for task in TASKS])
    correct = np.column_stack([calibration[f"{task}_correct"].to_numpy() for task in TASKS])
    groups = [np.flatnonzero(calibration.video_id.to_numpy() == video_id) for video_id in calibration.video_id.unique()]
    utility = np.array([UTILITY[task] for task in TASKS])
    best = -1.0
    best_specificity = -1.0
    for threshold in candidates:
        claim = np.full(len(calibration), -1, dtype=np.int8)
        for task_index in reversed(range(len(TASKS))):
            claim[risk[:, task_index] <= threshold] = task_index
        resolved = claim >= 0
        selected_correct = np.ones(len(calibration), dtype=bool)
        selected_correct[resolved] = correct[np.flatnonzero(resolved), claim[resolved]]
        failures = resolved & ~selected_correct
        active = 0
        valid = True
        specificities = []
        for indices in groups:
            count = int(resolved[indices].sum())
            if count:
                active += 1
                if failures[indices].sum() / count > 0.10 + 1e-12:
                    valid = False
            group_claim = claim[indices]
            specificities.append(float(utility[group_claim[group_claim >= 0]].sum() / len(indices)))
        valid = valid and active >= 5
        specificity = float(np.mean(specificities))
        if valid and specificity > best_specificity:
            best, best_specificity = float(threshold), float(specificity)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol-name", default="CLAIMTRACK_TAG_MINIMAL_V1_EVAL")
    args = parser.parse_args()

    cache = args.output.with_name(args.output.stem + "_frames.pkl")
    if cache.exists():
        data = pd.read_pickle(cache)
    else:
        protocol = json.loads(args.selection.read_text(encoding="utf-8"))
        parts = []
        for split, videos in protocol["selected"].items():
            parts.extend(load_video(args.data_root, args.probe_dir, video, split) for video in videos)
        data = pd.concat(parts, ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        data.to_pickle(cache)
    train, calibration, test = (data[data.split == name].copy() for name in ("train", "calibration", "test"))

    result = {"protocol": args.protocol_name, "methods": {}}
    for method in ("learned", "raw_score", "size"):
        models = fit_risk_models(train, method)
        for split_frame in (calibration, test):
            add_risks(split_frame, models, method)
        threshold = calibrate(calibration, method)
        cal_summary = summaries(calibration, choose(calibration, method, threshold))
        test_summary = summaries(test, choose(test, method, threshold))
        result["methods"][method] = {
            "calibrated_threshold": threshold,
            "calibration_video_macro": cal_summary.mean(numeric_only=True).to_dict(),
            "test_video_macro": test_summary.mean(numeric_only=True).to_dict(),
            "test_per_video": test_summary.to_dict(orient="records"),
        }

    oracle_claims = np.array(
        ["mask" if row.mask_correct else "box" if row.box_correct else "point" if row.point_correct else "unresolved" for row in test.itertuples()],
        dtype=object,
    )
    oracle = summaries(test, oracle_claims)
    result["oracle_test_video_macro"] = oracle.mean(numeric_only=True).to_dict()
    result["oracle_test_per_video"] = oracle.to_dict(orient="records")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
