"""Frozen pilot for calibrated point-track reacquisition regions on ITTO-MOSE."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


TRACKERS = ("cotracker_online", "tapir")
CENTERS = ("cotracker", "tapir", "mean")
SCALES = ("constant", "gap", "disagreement", "joint")


def qhigher(values: np.ndarray, q: float) -> float:
    return float(np.quantile(values, q, method="higher"))


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0
        i = j
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def load_pair(root: Path, video_id: str) -> dict:
    a = np.load(root / f"{video_id}_{TRACKERS[0]}.npz")
    b = np.load(root / f"{video_id}_{TRACKERS[1]}.npz")
    for key in ("human_xy_256", "human_visible"):
        if not np.array_equal(a[key], b[key]):
            raise RuntimeError(f"Human arrays differ for {video_id}: {key}")
    return {
        "cotracker": a["tracks_xy_256"].astype(float),
        "tapir": b["tracks_xy_256"].astype(float),
        "cotracker_visible": a["visible"].astype(bool),
        "tapir_visible": b["visible"].astype(bool),
        "human": a["human_xy_256"].astype(float),
        "human_visible": a["human_visible"].astype(bool),
    }


def extract_events(video_id: str, arrays: dict) -> list[dict]:
    events = []
    vis = arrays["human_visible"]
    for track in range(vis.shape[0]):
        for frame in range(1, vis.shape[1]):
            if not (vis[track, frame] and not vis[track, frame - 1] and vis[track, :frame].any()):
                continue
            gap = 1
            while frame - gap - 1 >= 0 and not vis[track, frame - gap - 1]:
                gap += 1
            cot = arrays["cotracker"][track, frame]
            tap = arrays["tapir"][track, frame]
            human = arrays["human"][track, frame]
            mean = (cot + tap) / 2.0
            events.append({
                "video": video_id,
                "track": track,
                "frame": frame,
                "gap": gap,
                "disagreement": float(np.linalg.norm(cot - tap)),
                "either_invisible": bool(
                    not arrays["cotracker_visible"][track, frame]
                    or not arrays["tapir_visible"][track, frame]
                ),
                "errors": {
                    "cotracker": float(np.linalg.norm(cot - human)),
                    "tapir": float(np.linalg.norm(tap - human)),
                    "mean": float(np.linalg.norm(mean - human)),
                },
            })
    return events


def attach_scales(events: list[dict], median_gap: float, median_disagreement: float) -> None:
    for event in events:
        gap = np.sqrt(1.0 + event["gap"] / median_gap)
        disagreement = np.sqrt(1.0 + event["disagreement"] / median_disagreement)
        event["scales"] = {
            "constant": 1.0,
            "gap": float(gap),
            "disagreement": float(disagreement),
            "joint": float(gap * disagreement * (1.5 if event["either_invisible"] else 1.0)),
        }


def calibrate(events: list[dict], center: str, scale: str) -> tuple[float, dict[str, float]]:
    by_video = defaultdict(list)
    for event in events:
        by_video[event["video"]].append(event["errors"][center] / event["scales"][scale])
    video_scores = {video: qhigher(np.asarray(values), 0.9) for video, values in by_video.items()}
    return max(video_scores.values()), video_scores


def evaluate(events: list[dict], center: str, scale: str, q: float) -> dict:
    rows = []
    per_video = {}
    for event in events:
        radius = q * event["scales"][scale]
        rows.append((event["video"], event["gap"], event["errors"][center], radius))
    for video in sorted({r[0] for r in rows}):
        subset = [r for r in rows if r[0] == video]
        radii = np.asarray([r[3] for r in subset])
        errors = np.asarray([r[2] for r in subset])
        per_video[video] = {
            "events": len(subset),
            "coverage": float(np.mean(errors <= radii)),
            "mean_radius": float(np.mean(radii)),
            "p90_radius": qhigher(radii, 0.9),
            "mean_error": float(np.mean(errors)),
        }
    errors = np.asarray([r[2] for r in rows])
    radii = np.asarray([r[3] for r in rows])
    long_mask = np.asarray([r[1] >= 10 for r in rows])
    return {
        "events": len(rows),
        "event_macro_coverage": float(np.mean(errors <= radii)),
        "video_macro_coverage": float(np.mean([v["coverage"] for v in per_video.values()])),
        "event_macro_mean_radius": float(np.mean(radii)),
        "video_macro_mean_radius": float(np.mean([v["mean_radius"] for v in per_video.values()])),
        "event_p90_radius": qhigher(radii, 0.9),
        "long_gap_ge10_events": int(long_mask.sum()),
        "long_gap_ge10_coverage": float(np.mean(errors[long_mask] <= radii[long_mask])),
        "long_gap_ge10_mean_radius": float(np.mean(radii[long_mask])),
        "per_video": per_video,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    calibration_ids = [row["video_id"] for row in selection["selected"]["train"]]
    test_ids = [row["video_id"] for row in selection["selected"]["test"]]
    calibration = []
    test = []
    for video_id in calibration_ids:
        calibration.extend(extract_events(video_id, load_pair(args.proxy_root, video_id)))
    for video_id in test_ids:
        test.extend(extract_events(video_id, load_pair(args.proxy_root, video_id)))

    median_gap = float(np.median([e["gap"] for e in calibration]))
    positive_disagreement = [e["disagreement"] for e in calibration if e["disagreement"] > 0]
    median_disagreement = float(np.median(positive_disagreement))
    attach_scales(calibration, median_gap, median_disagreement)
    attach_scales(test, median_gap, median_disagreement)

    result = {
        "protocol": "ITTO_REACQUISITION_CERTIFICATE_V1",
        "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        "freeze_sha256": hashlib.sha256(args.freeze.read_bytes()).hexdigest(),
        "calibration_events": len(calibration),
        "test_events": len(test),
        "calibration_median_gap": median_gap,
        "calibration_median_disagreement": median_disagreement,
        "scale_error_spearman_test": {},
        "methods": {},
    }
    for center in CENTERS:
        center_errors = np.asarray([e["errors"][center] for e in test])
        result["scale_error_spearman_test"][center] = {
            scale: spearman(np.asarray([e["scales"][scale] for e in test]), center_errors)
            for scale in SCALES
        }
        result["methods"][center] = {}
        for scale in SCALES:
            q, calibration_video_scores = calibrate(calibration, center, scale)
            result["methods"][center][scale] = {
                "q": q,
                "calibration_video_q90_scores": calibration_video_scores,
                "test": evaluate(test, center, scale, q),
            }

    baseline = result["methods"]["mean"]["constant"]["test"]
    candidate = result["methods"]["mean"]["joint"]["test"]
    improved_videos = sum(
        candidate["per_video"][v]["mean_radius"] < baseline["per_video"][v]["mean_radius"]
        for v in baseline["per_video"]
    )
    reduction = 1.0 - candidate["event_macro_mean_radius"] / baseline["event_macro_mean_radius"]
    checks = {
        "video_macro_coverage_ge_0_85": candidate["video_macro_coverage"] >= 0.85,
        "coverage_drop_le_0_02": candidate["video_macro_coverage"] >= baseline["video_macro_coverage"] - 0.02,
        "mean_radius_reduction_ge_0_15": reduction >= 0.15,
        "smaller_radius_on_ge_6_of_8_videos": improved_videos >= 6,
    }
    result["primary_gate"] = {
        "baseline": "mean/constant",
        "candidate": "mean/joint",
        "event_macro_mean_radius_reduction": reduction,
        "videos_with_smaller_mean_radius": improved_videos,
        "checks": checks,
        "pass": all(checks.values()),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "calibration_events": len(calibration),
        "test_events": len(test),
        "baseline": {k: baseline[k] for k in ("video_macro_coverage", "event_macro_mean_radius")},
        "candidate": {k: candidate[k] for k in ("video_macro_coverage", "event_macro_mean_radius")},
        "primary_gate": result["primary_gate"],
    }, indent=2))


if __name__ == "__main__":
    main()
