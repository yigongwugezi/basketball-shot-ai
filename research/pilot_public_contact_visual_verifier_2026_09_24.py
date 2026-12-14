"""One fixed image-evidence pilot on observed public amateur hit frames."""

import json
import runpy
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


base = runpy.run_path(str(Path(__file__).with_name("pilot_public_contact_selectivity_2026_09_24.py")))
records = base["records"]
root = base["ROOT"]
resolution = base["RESOLUTION"]
by_video = defaultdict(list)
for record in records:
    by_video[record["video"]].append(record)


def patch(image, x, y, half=6):
    h, w = image.shape[:2]
    x, y = round(x), round(y)
    return cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_REFLECT_101)[
        y:y + 2 * half + 1, x:x + 2 * half + 1]


for video, items in by_video.items():
    domain = video.split("/")[0]
    stem = Path(video).stem
    pred = json.loads((root / "video_qa" / Path(video).parent.parent / f"{stem}_balltrack.json").read_text())["predictions"]
    with zipfile.ZipFile(root / f"{domain}.zip") as archive, tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "video.mp4"
        source.write_bytes(archive.read(video))
        cap = cv2.VideoCapture(str(source))
        width, height = resolution[video]
        for item in items:
            frame = item["frame"]
            position = pred[frame]
            x = position["x"] * width / 1920
            y = position["y"] * height / 1080
            images = []
            for index in (max(frame - 1, 0), frame, min(frame + 1, len(pred) - 1)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = cap.read()
                if not ok:
                    raise ValueError((video, index))
                images.append(patch(image, x, y).astype(np.float32) / 255)
            center = images[1]
            gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
            core = gray[4:9, 4:9]
            ring = np.concatenate([gray[:3].ravel(), gray[-3:].ravel(),
                                   gray[3:-3, :3].ravel(), gray[3:-3, -3:].ravel()])
            item["visual"] = [float(core.mean() - ring.mean()), float(core.std()),
                              float(hsv[4:9, 4:9, 1].mean()),
                              float(np.abs(center - images[0]).mean()),
                              float(np.abs(center - images[2]).mean())]
        cap.release()

matches = sorted({r["match"] for r in records})
scores = {}
for heldout in matches:
    train = [r for r in records if r["match"] != heldout]
    test = [r for r in records if r["match"] == heldout]
    X = np.array([r["features"] + r["visual"] for r in train])
    y = np.array([r["correct"] for r in train])
    mean, scale = X.mean(axis=0), X.std(axis=0).clip(min=1e-6)
    design = np.column_stack([np.ones(len(train)), (X - mean) / scale])
    weights = np.linalg.solve(design.T @ design + np.diag([0] + [.1] * X.shape[1]), design.T @ y)
    Xtest = np.array([r["features"] + r["visual"] for r in test])
    predicted = np.column_stack([np.ones(len(test)), (Xtest - mean) / scale]) @ weights
    scores[heldout] = {}
    for fraction in (.5, .75):
        k = round(len(test) * fraction)
        ranking = sorted(range(len(test)), key=lambda i: (-predicted[i], test[i]["video"], test[i]["frame"]))[:k]
        scores[heldout][str(fraction)] = {"accepted": k,
                                          "correct": sum(test[i]["correct"] for i in ranking),
                                          "risk": 1 - sum(test[i]["correct"] for i in ranking) / k}

summary = {str(f): {"accepted": sum(scores[m][str(f)]["accepted"] for m in matches),
                    "correct": sum(scores[m][str(f)]["correct"] for m in matches),
                    "match_macro_risk": sum(scores[m][str(f)]["risk"] for m in matches) / len(matches)}
           for f in (.5, .75)}
output = {"protocol": "fixed 13x13 raw-image core/ring color and t±1 patch change; observed 4-match LOOM ridge; GT hit frames; same per-match accepted counts as prior pilot; exploratory",
          "per_match": scores, "summary": summary}
Path(__file__).with_name("public_contact_visual_verifier_pilot_2026-09-24.json").write_text(
    json.dumps(output, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
