"""One fixed local-appearance control for three public tracker trajectories."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from audit_itto_three_track_simple_selector_dev import SOURCES, features
from experiment_itto_reacquisition_certificate import extract_events, load_pair


def patch(image, xy, size):
    x, y = map(float, xy)
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        return None
    return cv2.getRectSubPix(image, (size, size), (x, y)).astype(np.float32)


def ncc(a, b):
    if a is None or b is None:
        return -1.0
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).mean() / (a.std() * b.std() + 1e-5))


def visual_features(query, previous, current, query_xy, previous_xy, current_xy):
    out = []
    for size in (9, 17):
        q = patch(query, query_xy, size)
        p = patch(previous, previous_xy, size)
        c = patch(current, current_xy, size)
        out.extend((ncc(q, c), ncc(p, c), float(c.std()) if c is not None else 0.0))
    out.append(float(patch(current, current_xy, 3) is not None))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--proxy-root", type=Path, required=True)
    parser.add_argument("--tapnextpp-tracks", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selected = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]["train"]
    events = []
    for item in selected:
        video_id = item["video_id"]
        arrays = load_pair(args.proxy_root, video_id)
        newer = np.load(args.tapnextpp_tracks / f"{video_id}_tapnextpp.npz")
        paths = np.stack((arrays["cotracker"], arrays["tapir"], newer["tracks_xy_256"]))
        visibility = np.stack((arrays["cotracker_visible"], arrays["tapir_visible"], newer["visible"]))
        cache = {}

        def frame(t):
            if t not in cache:
                image = cv2.imread(str(args.frames_root / video_id / f"{t:05d}.jpg"), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise FileNotFoundError((video_id, t))
                cache[t] = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
            return cache[t]

        for event in extract_events(video_id, arrays):
            k, t = event["track"], event["frame"]
            if t == 0:
                continue
            gt = arrays["human"][k, t]
            errors = np.linalg.norm(paths[:, k, t] - gt[None], axis=1)
            base = features(paths[:, k], visibility[:, k, t], t)
            appearance = np.asarray([
                visual_features(frame(0), frame(t - 1), frame(t),
                                arrays["human"][k, 0], paths[i, k, t - 1], paths[i, k, t])
                for i in range(3)
            ], dtype=np.float32)
            events.append({"video": video_id, "track": k, "frame": t,
                           "features": np.concatenate((base, appearance), axis=1),
                           "errors": errors, "old_all_wrong": bool(min(errors[:2]) > 16)})
        print("LOADED", video_id, len(cache), flush=True)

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
            probabilities = model.predict_proba(event["features"])[:, 1]
            choice = int(np.argmax(probabilities))
            rows.append({"video": video_id, "track": event["track"], "frame": event["frame"],
                         "old_all_wrong": event["old_all_wrong"],
                         "errors": {name: float(error) for name, error in zip(SOURCES, event["errors"])},
                         "probabilities": {name: float(value) for name, value in zip(SOURCES, probabilities)},
                         "selected": SOURCES[choice], "selected_error": float(event["errors"][choice]),
                         "accepted_at_p05": bool(probabilities[choice] >= 0.5),
                         "oracle_error": float(min(event["errors"]))})
        print("SCORED", video_id, len(held), flush=True)
    args.output.write_text(json.dumps({"protocol": "ITTO_THREE_TRACK_VISUAL_SELECTOR_DEV_V1",
                                       "rows": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
