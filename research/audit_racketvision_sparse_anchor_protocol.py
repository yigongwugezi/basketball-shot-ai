"""Audit whether RacketVision sparse human labels support leakage-free forecasting.

Reads only the small public annotation and interpolated-track files downloaded from
the official Hugging Face dataset.  It never treats adjacent windows as independent
sources and reports clip/match counts separately from frame counts.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def quantiles(values):
    if not values:
        return None
    x = np.asarray(values, dtype=float)
    return {
        "count": int(x.size),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p90": float(np.quantile(x, 0.90)),
        "p95": float(np.quantile(x, 0.95)),
        "p99": float(np.quantile(x, 0.99)),
        "max": float(x.max()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    info = json.loads((args.root / "annotations/dataset_info.json").read_text())
    split_of = {uid: split for split, uids in info["splits"].items() for uid in uids}
    by_sport = defaultdict(lambda: {
        "clips": 0, "matches": set(), "frames": 0,
        "annotated": 0, "human_visible": 0, "human_absent": 0,
        "visible_and_track_visible": 0, "visible_but_track_missing": 0,
        "absent_but_track_visible": 0, "absent_and_track_missing": 0,
        "location_errors_px": [], "annotation_gaps_frames": [],
        "high_turn_errors_px": [], "low_turn_errors_px": [],
        "eligible_h20_f5_windows": 0,
        "eligible_windows_with_any_human_future": 0,
        "eligible_windows_with_visible_human_future": 0,
    })
    split_matches = defaultdict(set)
    json_csv_mismatches = 0
    missing_files = []

    for clip in info["clips"]:
        uid = int(clip["clip_uid"])
        sport, match, rnd = clip["sport"], clip["match_id"], clip["round_id"]
        s = by_sport[sport]
        s["clips"] += 1
        s["matches"].add(match)
        s["frames"] += int(clip["frame_number"])
        split_matches[split_of.get(uid, "missing")].add((sport, match))

        ann_path = args.root / "annotations/clip_annot" / f"{uid}.json"
        gt_csv_path = args.root / sport / "all" / match / "csv" / f"{rnd}_ball.csv"
        track_path = args.root / sport / "interp_ball" / match / rnd / "results.csv"
        if not (ann_path.exists() and gt_csv_path.exists() and track_path.exists()):
            missing_files.append(uid)
            continue

        ann = json.loads(ann_path.read_text())
        gt_csv = pd.read_csv(gt_csv_path)
        track = pd.read_csv(track_path).set_index("Frame")
        csv_rows = {int(r.Frame): (int(r.Visibility), float(r.X), float(r.Y))
                    for r in gt_csv.itertuples()}
        labels = {}
        for frame_s, obj in ann["annotation"].items():
            frame = int(frame_s)
            vis, x, y = obj["ball"]
            labels[frame] = (int(vis), float(x), float(y))
            if frame not in csv_rows or csv_rows[frame] != labels[frame]:
                json_csv_mismatches += 1

        frames = sorted(labels)
        s["annotated"] += len(frames)
        s["annotation_gaps_frames"].extend(np.diff(frames).tolist())
        per_frame_err = {}
        for frame in frames:
            vis, x, y = labels[frame]
            pred = track.loc[frame] if frame in track.index else None
            pred_vis = bool(pred is not None and int(pred.Visibility) > 0 and
                            not (float(pred.X) == 0 and float(pred.Y) == 0))
            if vis:
                s["human_visible"] += 1
                if pred_vis:
                    err = math.hypot(float(pred.X) - x, float(pred.Y) - y)
                    s["visible_and_track_visible"] += 1
                    s["location_errors_px"].append(err)
                    per_frame_err[frame] = err
                else:
                    s["visible_but_track_missing"] += 1
            else:
                s["human_absent"] += 1
                key = "absent_but_track_visible" if pred_vis else "absent_and_track_missing"
                s[key] += 1

        # A label-only proxy for abrupt dynamics: angle between consecutive
        # displacement vectors. It is diagnostic, not a claimed contact label.
        visible = [(f, labels[f][1], labels[f][2]) for f in frames if labels[f][0]]
        for a, b, c in zip(visible, visible[1:], visible[2:]):
            if b[0] - a[0] > 15 or c[0] - b[0] > 15 or b[0] not in per_frame_err:
                continue
            v1 = np.array([(b[1] - a[1]) / (b[0] - a[0]), (b[2] - a[2]) / (b[0] - a[0])])
            v2 = np.array([(c[1] - b[1]) / (c[0] - b[0]), (c[2] - b[2]) / (c[0] - b[0])])
            denom = np.linalg.norm(v1) * np.linalg.norm(v2)
            if denom == 0:
                continue
            angle = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / denom, -1, 1))))
            bucket = "high_turn_errors_px" if angle >= 60 else "low_turn_errors_px"
            s[bucket].append(per_frame_err[b[0]])

        # Match the official h20/f5 eligibility rule, but preserve absolute frames.
        occupied = ((track.X != 0) | (track.Y != 0) | (track.Visibility != 0)).to_numpy()
        label_frames = set(frames)
        visible_frames = {f for f, (v, _, _) in labels.items() if v}
        for start in range(max(0, len(track) - 25 + 1)):
            if not occupied[start:start + 25].all():
                continue
            s["eligible_h20_f5_windows"] += 1
            future = set(range(start + 20, start + 25))
            s["eligible_windows_with_any_human_future"] += bool(future & label_frames)
            s["eligible_windows_with_visible_human_future"] += bool(future & visible_frames)

    sports_out = {}
    for sport, raw in sorted(by_sport.items()):
        d = dict(raw)
        d["matches"] = len(d["matches"])
        for key in ["location_errors_px", "annotation_gaps_frames",
                    "high_turn_errors_px", "low_turn_errors_px"]:
            d[key] = quantiles(d[key])
        visible = d["human_visible"]
        absent = d["human_absent"]
        d["tracker_recall_on_human_visible"] = (
            d["visible_and_track_visible"] / visible if visible else None)
        d["tracker_false_positive_rate_on_human_absent"] = (
            d["absent_but_track_visible"] / absent if absent else None)
        eligible = d["eligible_h20_f5_windows"]
        d["fraction_eligible_windows_with_visible_human_future"] = (
            d["eligible_windows_with_visible_human_future"] / eligible if eligible else None)
        sports_out[sport] = d

    split_overlap = {}
    for a in split_matches:
        for b in split_matches:
            if a < b:
                split_overlap[f"{a}__{b}"] = len(split_matches[a] & split_matches[b])

    out = {
        "source": "official RacketVision Hugging Face annotations + interp_ball",
        "human_label_semantics": "clip_annot annotation[frame].ball = [visibility, x, y]",
        "sports": sports_out,
        "metadata_split_match_counts": {k: len(v) for k, v in split_matches.items()},
        "metadata_split_match_overlap": split_overlap,
        "json_vs_sparse_csv_row_mismatches": json_csv_mismatches,
        "missing_required_file_clip_uids": missing_files,
        "cautions": [
            "high_turn is a sparse-label direction-change proxy, not a human contact annotation",
            "window counts are correlated and are never reported as independent source counts",
            "interp_ball is tracker output with short gaps linearly interpolated, not human truth",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
