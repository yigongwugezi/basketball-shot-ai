"""Exploratory video-split ranker for open-set ITTO reacquisition repair.

The ranker is trained on the eight frozen development videos and evaluated on
the eight already-observed test videos.  It is development evidence only.  GT
is used for training labels and post-selection scoring, never for test-time
candidate generation or features.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from experiment_itto_reacquisition_certificate import extract_events, load_pair
from probe_itto_reacquisition_hypothesis_expansion import proposals


def nearest_prior_visible(human_visible: np.ndarray, track: int, frame: int) -> int:
    prior = np.flatnonzero(human_visible[track, :frame])
    return int(prior[-1])


def candidate_features(event: dict, arrays: dict, candidates: list[dict]) -> tuple[np.ndarray, list[dict]]:
    track, frame = event["track"], event["frame"]
    cot = arrays["cotracker"][track, frame]
    tap = arrays["tapir"][track, frame]
    mean = (cot + tap) / 2.0
    prior_frame = nearest_prior_visible(arrays["human_visible"], track, frame)
    cot_prior = arrays["cotracker"][track, prior_frame]
    tap_prior = arrays["tapir"][track, prior_frame]
    teacher_rows = [
        {"xy": cot, "source": "cotracker", "score": -1.0, "rank": -1, "size": 0},
        {"xy": tap, "source": "tapir", "score": -1.0, "rank": -1, "size": 0},
        {"xy": mean, "source": "mean", "score": -1.0, "rank": -1, "size": 0},
    ]
    rows = teacher_rows + [dict(c, source="proposal", rank=i) for i, c in enumerate(candidates)]
    feats = []
    for row in rows:
        xy = np.asarray(row["xy"], float)
        source = row["source"]
        feats.append([
            float(source == "cotracker"), float(source == "tapir"),
            float(source == "mean"), float(source == "proposal"),
            np.log1p(event["gap"]), event["disagreement"] / 256.0,
            float(event["either_invisible"]),
            float(not arrays["cotracker_visible"][track, frame]),
            float(not arrays["tapir_visible"][track, frame]),
            float(row["score"]), np.log1p(max(0, row["rank"])) / np.log(20.0),
            float(row["size"] == 9), float(row["size"] == 15), float(row["size"] == 23),
            np.linalg.norm(xy - cot) / 256.0,
            np.linalg.norm(xy - tap) / 256.0,
            np.linalg.norm(xy - mean) / 256.0,
            np.linalg.norm(xy - cot_prior) / 256.0,
            np.linalg.norm(xy - tap_prior) / 256.0,
            np.linalg.norm(cot - cot_prior) / 256.0,
            np.linalg.norm(tap - tap_prior) / 256.0,
        ])
    return np.asarray(feats, np.float32), rows


def collect(split: str, selection: dict, proxy_root: Path, frames_root: Path) -> list[dict]:
    output = []
    for item in selection["selected"][split]:
        video_id = item["video_id"]
        arrays = load_pair(proxy_root, video_id)
        events = extract_events(video_id, arrays)
        needed = sorted({0, *[e["frame"] for e in events]})
        frames = {}
        for frame in needed:
            image = cv2.imread(str(frames_root / video_id / f"{frame:05d}.jpg"), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(video_id, frame)
            frames[frame] = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        for event in events:
            track, frame = event["track"], event["frame"]
            query_xy = arrays["human"][track, 0]
            props = proposals(frames[0], frames[frame], query_xy)
            if not props:
                continue
            x, rows = candidate_features(event, arrays, props)
            gt = arrays["human"][track, frame]
            errors = np.asarray([np.linalg.norm(np.asarray(r["xy"]) - gt) for r in rows])
            output.append({
                "video": video_id, "track": track, "frame": frame,
                "x": x, "rows": rows, "errors": errors,
            })
        print(split, video_id, len(events), flush=True)
    return output


def fit_models(events: list[dict]) -> dict:
    x = np.concatenate([e["x"] for e in events])
    errors = np.concatenate([e["errors"] for e in events])
    sample_weight = np.concatenate([np.full(len(e["errors"]), 1.0 / len(e["errors"])) for e in events])
    classifier = HistGradientBoostingClassifier(
        loss="log_loss", max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=30, l2_regularization=1.0, random_state=42,
    ).fit(x, errors <= 16.0, sample_weight=sample_weight)
    regressor = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=30, l2_regularization=1.0, random_state=42,
    ).fit(x, np.log1p(errors), sample_weight=sample_weight)
    return {"classifier": classifier, "regressor": regressor}


def conservative_index(event: dict, classifier, margin: float, min_probability: float) -> int:
    probs = classifier.predict_proba(event["x"])[:, 1]
    teacher_index = int(np.argmax(probs[:3]))
    proposal_indices = np.arange(3, len(probs))
    proposal_index = int(proposal_indices[np.argmax(probs[proposal_indices])])
    if probs[proposal_index] >= min_probability and probs[proposal_index] >= probs[teacher_index] + margin:
        return proposal_index
    return teacher_index


def choose_conservative_thresholds(events: list[dict], template) -> dict:
    videos = sorted({e["video"] for e in events})
    oof = []
    for held_out in videos:
        train = [e for e in events if e["video"] != held_out]
        valid = [e for e in events if e["video"] == held_out]
        x = np.concatenate([e["x"] for e in train])
        errors = np.concatenate([e["errors"] for e in train])
        weights = np.concatenate([np.full(len(e["errors"]), 1.0 / len(e["errors"])) for e in train])
        model = clone(template).fit(x, errors <= 16.0, sample_weight=weights)
        for event in valid:
            probs = model.predict_proba(event["x"])[:, 1]
            teacher_index = int(np.argmax(probs[:3]))
            proposal_indices = np.arange(3, len(probs))
            proposal_index = int(proposal_indices[np.argmax(probs[proposal_indices])])
            oof.append({"video": held_out, "errors": event["errors"], "teacher": teacher_index,
                        "proposal": proposal_index, "teacher_p": float(probs[teacher_index]),
                        "proposal_p": float(probs[proposal_index])})
    candidates = []
    for margin in np.linspace(0.0, 0.5, 11):
        for min_probability in np.linspace(0.5, 0.95, 10):
            by_video = defaultdict(list)
            chosen_proposals = 0
            for row in oof:
                use_proposal = row["proposal_p"] >= min_probability and row["proposal_p"] >= row["teacher_p"] + margin
                index = row["proposal"] if use_proposal else row["teacher"]
                chosen_proposals += int(use_proposal)
                by_video[row["video"]].append(float(row["errors"][index]))
            success = float(np.mean([np.mean(np.asarray(v) <= 16) for v in by_video.values()]))
            mean_error = float(np.mean([np.mean(v) for v in by_video.values()]))
            candidates.append((success, -mean_error, -chosen_proposals, float(margin), float(min_probability)))
    best = max(candidates)
    return {"margin": best[3], "min_probability": best[4], "oof_video_macro_success_le16": best[0],
            "oof_video_macro_mean_error": -best[1], "oof_proposals_selected": -best[2]}


def selections(event: dict, models: dict, conservative: dict) -> dict[str, int]:
    errors, rows, x = event["errors"], event["rows"], event["x"]
    proposal_indices = [i for i, r in enumerate(rows) if r["source"] == "proposal"]
    return {
        "cotracker": 0,
        "tapir": 1,
        "mean": 2,
        "teacher_oracle": int(np.argmin(errors[:2])),
        "proposal_top1": proposal_indices[0],
        "expanded_oracle": int(np.argmin(errors)),
        "hgb_classifier": int(np.argmax(models["classifier"].predict_proba(x)[:, 1])),
        "hgb_regressor": int(np.argmin(models["regressor"].predict(x))),
        "conservative_classifier": conservative_index(
            event, models["classifier"], conservative["margin"], conservative["min_probability"]
        ),
    }


def summarize(events: list[dict], models: dict, conservative: dict) -> dict:
    records = []
    for event in events:
        for method, index in selections(event, models, conservative).items():
            records.append({"video": event["video"], "method": method, "error": float(event["errors"][index]),
                            "source": event["rows"][index]["source"]})
    methods = sorted({r["method"] for r in records})
    result = {}
    for method in methods:
        subset = [r for r in records if r["method"] == method]
        per_video = {}
        for video in sorted({r["video"] for r in subset}):
            values = np.asarray([r["error"] for r in subset if r["video"] == video])
            per_video[video] = {"events": len(values), "mean_error": float(values.mean()),
                                "success_le16": float(np.mean(values <= 16))}
        values = np.asarray([r["error"] for r in subset])
        source_counts = defaultdict(int)
        for row in subset:
            source_counts[row["source"]] += 1
        result[method] = {
            "events": len(values), "mean_error": float(values.mean()),
            "median_error": float(np.median(values)), "success_le16": float(np.mean(values <= 16)),
            "video_macro_mean_error": float(np.mean([v["mean_error"] for v in per_video.values()])),
            "video_macro_success_le16": float(np.mean([v["success_le16"] for v in per_video.values()])),
            "selected_source_counts": dict(source_counts), "per_video": per_video,
        }
    for name in ("hgb_classifier", "hgb_regressor", "conservative_classifier"):
        result[name]["videos_better_mean_error_than_best_single_teacher"] = int(sum(
            result[name]["per_video"][v]["mean_error"] < min(
                result["cotracker"]["per_video"][v]["mean_error"],
                result["tapir"]["per_video"][v]["mean_error"],
            ) for v in result[name]["per_video"]
        ))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy-root", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    train = collect("train", selection, args.proxy_root, args.frames_root)
    test = collect("test", selection, args.proxy_root, args.frames_root)
    models = fit_models(train)
    conservative = choose_conservative_thresholds(train, models["classifier"])
    result = {
        "status": "POST_HOC_DEVELOPMENT_TEST_ALREADY_OBSERVED",
        "protocol": "GT trains ranker on 8 train videos only; test candidate generation/features are label-free; videos remain the independent unit",
        "train_events": len(train), "test_events": len(test),
        "feature_count": int(train[0]["x"].shape[1]),
        "conservative_threshold_selection": conservative,
        "test": summarize(test, models, conservative),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
