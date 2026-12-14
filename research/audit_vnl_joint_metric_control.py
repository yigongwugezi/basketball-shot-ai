"""Control for whether an event-location metric checks class, time and point jointly."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).parent
truth = json.loads((root / "vnl_public_test.json").read_text(encoding="utf-8"))
classes = ("serve", "receive", "set", "spike", "block", "score")
rotate = dict(zip(classes, classes[1:] + classes[:1]))


def joint_ap(pred, label, frame_tol, pixel_tol):
    gold = defaultdict(list)
    for row in truth:
        for event in row["events"]:
            if event["label"] == label:
                gold[row["video"]].append(event)
    predictions = [
        (row["video"], event)
        for row in pred
        for event in row["events"]
        if event["label"] == label
    ]
    used = set()
    precisions = []
    for rank, (video, event) in enumerate(predictions, 1):
        candidates = []
        for j, target in enumerate(gold[video]):
            if (video, j) in used:
                continue
            dt = abs(event["frame"] - target["frame"])
            dp = int(np.linalg.norm((np.array(event["xy"]) - np.array(target["xy"])) * 224))
            if dt <= frame_tol and dp <= pixel_tol:
                candidates.append((dt, dp, j))
        if candidates:
            _, _, j = min(candidates)
            used.add((video, j))
            precisions.append(len(used) / rank)
    maxima = np.maximum.accumulate(precisions[::-1])[::-1] if precisions else []
    return float(np.sum(maxima) / sum(map(len, gold.values())))


def scores(pred):
    return {
        f"f{ft}_p{pt}": round(float(np.mean([joint_ap(pred, label, ft, pt) for label in classes])), 6)
        for ft in (0, 1, 2, 4)
        for pt in (2, 4, 6)
    }


permuted = json.loads(json.dumps(truth))
for row in permuted:
    for event in row["events"]:
        event["label"] = rotate[event["label"]]
report = {"protocol": "class+time+location one-to-one AP, normalized xy*224, equal score, no NMS", "self": scores(truth), "permuted": scores(permuted)}
for key, value in report.items():
    if isinstance(value, dict):
        print(key, round(float(np.mean(list(value.values()))), 6), value["f0_p2"], value["f4_p6"])
out = root / "vnl_joint_metric_control_2026-09-27.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(out)
