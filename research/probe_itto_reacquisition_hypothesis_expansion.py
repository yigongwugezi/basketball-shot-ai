"""Exploratory label-free global proposal oracle for failed ITTO reacquisitions.

The generator uses only the task-provided frame-0 query location and video RGB.
Ground truth is used after proposal generation for evaluation only.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from experiment_itto_reacquisition_certificate import extract_events, load_pair


def crop_reflect(image: np.ndarray, center: np.ndarray, size: int) -> np.ndarray:
    half = size // 2
    padded = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_REFLECT_101)
    x = int(round(float(center[0]))) + half
    y = int(round(float(center[1]))) + half
    return padded[y - half : y + half + 1, x - half : x + half + 1].copy()


def local_maxima(response: np.ndarray, k: int, radius: int) -> list[tuple[float, int, int]]:
    work = response.copy()
    peaks = []
    for _ in range(k):
        _, value, _, loc = cv2.minMaxLoc(work)
        x, y = loc
        peaks.append((float(value), x, y))
        y0, y1 = max(0, y - radius), min(work.shape[0], y + radius + 1)
        x0, x1 = max(0, x - radius), min(work.shape[1], x + radius + 1)
        work[y0:y1, x0:x1] = -np.inf
    return peaks


def proposals(query_frame: np.ndarray, target_frame: np.ndarray, query_xy: np.ndarray) -> list[dict]:
    query_lab = cv2.cvtColor(query_frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    target_lab = cv2.cvtColor(target_frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    raw = []
    for size in (9, 15, 23):
        template = crop_reflect(query_lab, query_xy, size)
        if float(template.std()) < 1e-4:
            continue
        response = cv2.matchTemplate(target_lab, template, cv2.TM_CCOEFF_NORMED)
        half = size // 2
        for score, x, y in local_maxima(response, 12, max(3, size // 3)):
            raw.append({"score": score, "xy": np.asarray([x + half, y + half], float), "size": size})
    raw.sort(key=lambda row: row["score"], reverse=True)
    kept = []
    for row in raw:
        if all(np.linalg.norm(row["xy"] - old["xy"]) > 6 for old in kept):
            kept.append(row)
        if len(kept) == 20:
            break
    return kept


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {"events": 0}
    out = {"events": len(rows)}
    for key in ("teacher_best", "proposal_top1", "proposal_oracle5", "proposal_oracle20", "expanded_oracle20"):
        values = np.asarray([r[key] for r in rows])
        out[key] = {
            "mean_error": float(values.mean()),
            "median_error": float(np.median(values)),
            "success_le16": float(np.mean(values <= 16)),
            "success_le8": float(np.mean(values <= 8)),
        }
    out["new_recoveries_le16_beyond_teachers"] = int(sum(r["teacher_best"] > 16 and r["proposal_oracle20"] <= 16 for r in rows))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--proxy-root", type=Path, required=True)
    p.add_argument("--frames-root", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", default="test", choices=("train", "test"))
    args = p.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    rows = []
    for item in selection["selected"][args.split]:
        video_id = item["video_id"]
        arrays = load_pair(args.proxy_root, video_id)
        events = extract_events(video_id, arrays)
        needed = sorted({0, *[e["frame"] for e in events]})
        frames = {}
        for frame in needed:
            image = cv2.imread(str(args.frames_root / video_id / f"{frame:05d}.jpg"), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(video_id, frame)
            frames[frame] = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        query_frame = frames[0]
        for event in events:
            track = event["track"]
            gt = arrays["human"][track, event["frame"]]
            query_xy = arrays["human"][track, 0]
            candidates = proposals(query_frame, frames[event["frame"]], query_xy)
            if not candidates:
                continue
            errors = np.asarray([np.linalg.norm(c["xy"] - gt) for c in candidates])
            teacher_best = min(event["errors"]["cotracker"], event["errors"]["tapir"])
            rows.append({
                "video": video_id,
                "track": track,
                "frame": event["frame"],
                "gap": event["gap"],
                "teacher_best": float(teacher_best),
                "proposal_top1": float(errors[0]),
                "proposal_oracle5": float(errors[:5].min()),
                "proposal_oracle20": float(errors.min()),
                "expanded_oracle20": float(min(teacher_best, errors.min())),
            })
        print(video_id, len(events), flush=True)
    both_failed = [r for r in rows if r["teacher_best"] > 16]
    by_video = {video: aggregate([r for r in both_failed if r["video"] == video]) for video in sorted({r["video"] for r in rows})}
    result = {
        "analysis": "exploratory_hypothesis_expansion_oracle_no_gt_in_generator",
        "split": args.split,
        "all_reacquisition_events": aggregate(rows),
        "both_teachers_failed_gt16": aggregate(both_failed),
        "both_failed_per_video": by_video,
        "interpretation_rule": "Candidate feasibility requires proposal oracle@20 to recover a material fraction of events where both teachers exceed 16 px; top-1 is reported separately and is not an oracle claim."
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
