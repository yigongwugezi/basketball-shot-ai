"""Video-held-out simple selector for three frozen public point trackers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiment_itto_reacquisition_certificate import extract_events, load_pair


SOURCES = ("cotracker", "tapir", "tapnextpp")


def features(paths: np.ndarray, visibility: np.ndarray, frame: int) -> np.ndarray:
    endpoints = paths[:, frame]
    pairwise = np.linalg.norm(endpoints[:, None] - endpoints[None], axis=-1)
    out = []
    for i, path in enumerate(paths):
        row = [float(i == j) for j in range(3)]
        row.extend(visibility.astype(float).tolist())
        row.extend([float(pairwise[i, j]) for j in range(3) if j != i])
        row.extend([float(np.min(pairwise[i, np.arange(3) != i])),
                    float(np.mean(pairwise[i, np.arange(3) != i])),
                    float(np.linalg.norm(path[frame] - path[0])), float(frame)])
        for offset in (1, 4, 8):
            start = max(0, frame - offset)
            row.append(float(np.linalg.norm(path[frame] - path[start])))
        row.append(float(np.linalg.norm(np.diff(path[:frame + 1], axis=0), axis=1).sum()))
        out.append(row)
    return np.asarray(out, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--proxy-root", type=Path, required=True)
    ap.add_argument("--tapnextpp-tracks", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    selected = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]["train"]
    events = []
    for item in selected:
        video_id = item["video_id"]
        arrays = load_pair(args.proxy_root, video_id)
        newer = np.load(args.tapnextpp_tracks / f"{video_id}_tapnextpp.npz")
        paths = np.stack([arrays["cotracker"], arrays["tapir"], newer["tracks_xy_256"]])
        visibility = np.stack([arrays["cotracker_visible"], arrays["tapir_visible"], newer["visible"]])
        for event in extract_events(video_id, arrays):
            k, t = event["track"], event["frame"]
            gt = arrays["human"][k, t]
            errors = np.linalg.norm(paths[:, k, t] - gt[None], axis=1)
            event_features = features(paths[:, k], visibility[:, k, t], t)
            simple_vis = 2 if visibility[2, k, t] else 0 if visibility[0, k, t] else 1
            events.append({
                "video": video_id, "track": k, "frame": t,
                "features": event_features, "errors": errors,
                "simple_visibility_choice": int(simple_vis),
                "old_all_wrong": bool(min(errors[:2]) > 16),
            })
    rows = []
    for video_id in sorted({e["video"] for e in events}):
        train = [e for e in events if e["video"] != video_id]
        held = [e for e in events if e["video"] == video_id]
        x = np.concatenate([e["features"] for e in train])
        y = np.concatenate([(e["errors"] <= 16).astype(int) for e in train])
        model = HistGradientBoostingClassifier(max_iter=100, max_depth=3,
                                               learning_rate=0.05, min_samples_leaf=20,
                                               l2_regularization=1, random_state=0)
        model.fit(x, y)
        for event in held:
            p = model.predict_proba(event["features"])[:, 1]
            choice = int(np.argmax(p))
            rows.append({
                "video": video_id, "track": event["track"], "frame": event["frame"],
                "old_all_wrong": event["old_all_wrong"],
                "errors": {name: float(error) for name, error in zip(SOURCES, event["errors"])},
                "probabilities": {name: float(value) for name, value in zip(SOURCES, p)},
                "selected": SOURCES[choice], "selected_error": float(event["errors"][choice]),
                "accepted_at_p05": bool(p[choice] >= 0.5),
                "simple_visibility_error": float(event["errors"][event["simple_visibility_choice"]]),
                "oracle_error": float(min(event["errors"])),
            })
        print(video_id, len(held), flush=True)
    args.output.write_text(json.dumps({
        "protocol": "ITTO_THREE_REAL_TRACK_SIMPLE_SELECTOR_DEV_V1", "rows": rows,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
