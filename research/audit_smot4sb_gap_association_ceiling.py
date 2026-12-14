"""Oracle-detection association diagnostic, never a full tracker result."""

import collections
import json
import math
import zipfile
from pathlib import Path

DATA = Path(r"local/data/public_data/SMOT4SB_phase2_annotations.zip")
OUT = Path(__file__).with_name("smot4sb_gap_association_ceiling_2026-09-23.json")


def center(a):
    x, y, w, h = a["bbox"]
    return (x + w / 2, y + h / 2)


def dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def main():
    with zipfile.ZipFile(DATA) as z:
        d = json.loads(z.read("train.json"))
    images = {x["id"]: x for x in d["images"]}
    by_frame = collections.defaultdict(list)
    tracks = collections.defaultdict(list)
    end = collections.defaultdict(int)
    for im in d["images"]:
        end[im["video_id"]] = max(end[im["video_id"]], im["frame_id"])
    for a in d["annotations"]:
        im = images[a["image_id"]]
        v, f = im["video_id"], im["frame_id"]
        by_frame[(v, f)].append(a)
        tracks[(v, a["track_id"])].append((f, a))
    events = []
    for (v, tid), seq in tracks.items():
        seq.sort(key=lambda x: x[0])
        for i in range(1, len(seq)):
            left_f, left = seq[i - 1]
            right_f, right = seq[i]
            if right_f - left_f < 6 or right_f >= end[v] - 4:
                continue
            if not (right["bbox"][2] < 16 and right["bbox"][3] < 16):
                continue
            speed = dist(center(left), center(right)) / (right_f - left_f)
            if speed > 10:
                continue
            candidates = by_frame[(v, right_f)]
            p = center(left)
            nearest = min(candidates, key=lambda a: dist(p, center(a)))
            if i >= 2 and left_f > seq[i - 2][0]:
                older_f, older = seq[i - 2]
                dx = (p[0] - center(older)[0]) / (left_f - older_f)
                dy = (p[1] - center(older)[1]) / (left_f - older_f)
                pred = (p[0] + dx * (right_f - left_f), p[1] + dy * (right_f - left_f))
                linear = min(candidates, key=lambda a: dist(pred, center(a)))
                linear_correct = linear["track_id"] == tid
            else:
                linear_correct = None
            events.append({"video": v, "track": tid, "left_frame": left_f,
                           "right_frame": right_f, "gap": right_f - left_f - 1,
                           "endpoint_speed_px_per_frame": speed,
                           "candidates_at_end": len(candidates),
                           "nearest_position_correct": nearest["track_id"] == tid,
                           "linear_prediction_correct": linear_correct,
                           "nearest_other_distance": min((dist(center(right), center(a))
                                                           for a in candidates if a is not right), default=None)})
    result = {"description": "GT boxes used as oracle detections at return frame; filtering uses GT endpoints; association-only diagnostic, not method benefit", "events": events,
              "events_n": len(events), "videos_n": len({x["video"] for x in events}),
              "nearest_position_correct_n": sum(x["nearest_position_correct"] for x in events),
              "linear_prediction_correct_n": sum(x["linear_prediction_correct"] is True for x in events),
              "linear_prediction_defined_n": sum(x["linear_prediction_correct"] is not None for x in events),
              "events_other_within_16px": sum(x["nearest_other_distance"] is not None and x["nearest_other_distance"] < 16 for x in events)}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in result.items() if k != "events"})


if __name__ == "__main__":
    main()
