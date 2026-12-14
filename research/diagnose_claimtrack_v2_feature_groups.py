"""Post-hoc feature-group diagnosis for the frozen TAG hard-set probe.

This is exploratory: V2 test outcomes were already observed before the feature
groups were compared.  It may motivate a fresh confirmatory split, but it is
not confirmatory evidence by itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


TASKS = ("mask", "box", "point")


def fit(train: pd.DataFrame, features: list[str]):
    counts = train.groupby("video_id")["frame_idx"].transform("count")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    model.fit(
        train[features],
        (~train.mask_correct).astype(int),
        logisticregression__sample_weight=1 / counts,
    )
    return model


def calibrate(calibration: pd.DataFrame, risk: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([-1.0], np.quantile(risk, np.linspace(0, 1, 1001)))))
    videos = calibration.video_id.to_numpy()
    correct = calibration.mask_correct.to_numpy()
    best = -1.0
    best_coverage = -1.0
    for threshold in candidates:
        accepted = risk <= threshold
        active = 0
        valid = True
        coverages = []
        for video_id in calibration.video_id.unique():
            idx = videos == video_id
            chosen = accepted & idx
            count = int(chosen.sum())
            if count:
                active += 1
                if (~correct[chosen]).sum() / count > 0.10 + 1e-12:
                    valid = False
            coverages.append(float(chosen.sum() / idx.sum()))
        coverage = float(np.mean(coverages))
        if valid and active >= 5 and coverage > best_coverage:
            best = float(threshold)
            best_coverage = coverage
    return best


def summarize(frame: pd.DataFrame, risk: np.ndarray, threshold: float) -> dict:
    accepted = risk <= threshold
    rows = []
    for (video_id, source), group in frame.groupby(["video_id", "source"]):
        idx = group.index.to_numpy()
        chosen = accepted[idx]
        correct = group.mask_correct.to_numpy()
        count = int(chosen.sum())
        errors = int((chosen & ~correct).sum())
        rows.append(
            {
                "video_id": str(video_id),
                "source": source,
                "frames": len(group),
                "coverage": float(chosen.mean()),
                "accepted": count,
                "errors": errors,
                "failure_rate": float(errors / count) if count else 0.0,
            }
        )
    return {
        "video_macro_coverage": float(np.mean([r["coverage"] for r in rows])),
        "video_macro_failure_rate": float(np.mean([r["failure_rate"] for r in rows])),
        "videos_within_10pct": int(sum(r["failure_rate"] <= 0.10 + 1e-12 for r in rows)),
        "per_video": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = pd.read_pickle(args.frames).reset_index(drop=True)
    train = data[data.split == "train"].reset_index(drop=True)
    calibration = data[data.split == "calibration"].reset_index(drop=True)
    test = data[data.split == "test"].reset_index(drop=True)

    mask_native = [f"mask_{x}" for x in ("score", "area", "peak", "score_delta", "area_delta", "peak_delta")]
    all_native = [
        f"{task}_{name}"
        for task in TASKS
        for name in ("score", "area", "peak", "score_delta", "area_delta", "peak_delta")
    ]
    groups = {
        "mask_score_only": ["mask_score"],
        "mask_native": mask_native,
        "all_task_scores": [f"{task}_score" for task in TASKS],
        "cross_task_without_agreement": all_native,
        "agreement_only": ["branch_box_agreement"],
        "full": all_native + ["branch_box_agreement"],
    }

    result = {
        "status": "POST_HOC_EXPLORATORY_TEST_ALREADY_OBSERVED",
        "risk_budget": 0.10,
        "minimum_active_calibration_videos": 5,
        "target": "mask_correct",
        "groups": {},
    }
    for name, features in groups.items():
        model = fit(train, features)
        cal_risk = model.predict_proba(calibration[features])[:, 1]
        test_risk = model.predict_proba(test[features])[:, 1]
        threshold = calibrate(calibration, cal_risk)
        result["groups"][name] = {
            "features": features,
            "threshold": threshold,
            "calibration": summarize(calibration, cal_risk, threshold),
            "test": summarize(test, test_risk, threshold),
        }

    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
