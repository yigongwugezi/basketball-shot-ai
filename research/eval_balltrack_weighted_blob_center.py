"""Compare the published BallTrack blob center with a fixed weighted center."""

import csv
import json
from functools import lru_cache

import cv2
import numpy as np
import torch

from research import eval_balltrack_direct_threshold as base


OUT = base.TRAIN_ROOT / "balltrack_weighted_blob_center.json"


def weighted_point(hm, rect, sx, sy):
    x, y, w, h, _ = rect
    if not w or not h:
        return None
    crop = hm[y : y + h, x : x + w]
    weight = np.where(crop > 0.5, crop, 0.0)
    total = float(weight.sum())
    if total == 0:
        return None
    ys, xs = np.indices(crop.shape)
    cx = x + (float((weight * xs).sum()) / total) + 0.5
    cy = y + (float((weight * ys).sum()) / total) + 0.5
    return int(cx * sx), int(cy * sy)


def run_clip(infer, clip):
    paths, label_file, median_file, csv_file = base.paths_for(clip)
    labels = {int(row["Frame"]): row for row in csv.DictReader(label_file.open(newline=""))}
    cached = {int(row["Frame"]): row for row in csv.DictReader(csv_file.open(newline=""))}
    assert len(labels) == 50 and set(labels) <= set(cached)
    image = cv2.imread(paths[0])
    sy, sx = image.shape[0] / infer.height, image.shape[1] / infer.width
    median = np.load(median_file)["median"]
    median = cv2.resize(median, (infer.width, infer.height)) / 255.0
    median = np.moveaxis(np.expand_dims(median, 0), -1, 1)

    @lru_cache(maxsize=8)
    def frame(i):
        return cv2.resize(cv2.imread(paths[i]), (infer.width, infer.height)).astype(np.float32) / 255.0

    rows = {"official": [], "weighted": []}
    changed = []
    for f in sorted(labels):
        seq = np.stack([frame(j) for j in range(f - 3, f + 1)])
        data = np.concatenate([median, np.moveaxis(seq, -1, 1)], 0).reshape(-1, infer.height, infer.width)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            pred, _, _ = infer.model.forward(frames=torch.from_numpy(data).unsqueeze(0).float().to(infer.device))
        hm = pred[0, 0].detach().cpu().numpy()
        rect = infer._predict_location(hm)
        x, y, w, h, _ = rect
        official = None if not w or not h else (int((x + w / 2) * sx), int((y + h / 2) * sy))
        old = cached[f]
        assert (official or (0, 0)) == (int(old["X"]), int(old["Y"])), (clip, f)
        weighted = weighted_point(hm, rect, sx, sy)
        rows["official"].append((labels[f], official))
        rows["weighted"].append((labels[f], weighted))
        if weighted != official:
            changed.append({"frame": f, "official": official, "weighted": weighted})
    return {
        "official": base.score(rows["official"]),
        "weighted": base.score(rows["weighted"]),
        "changed": changed,
    }


def main():
    prior = base.prior
    infer = prior.BallInferencer(
        str(prior.SOURCE / "BallTrack/configs/tracknetv3_base.py"),
        str(prior.WEIGHT), device="cuda", thre=0.5, batchsize=1
    )
    report = {"protocol": "Fixed response-weighted centroid within official 0.5 max blob; select on train match2/3 equal-match F1, freeze to match4 and five val; original <4px", "clips": {}}
    for clip in base.TRAIN:
        report["clips"][clip] = run_clip(infer, clip)
        print(clip, report["clips"][clip]["official"]["f1"], report["clips"][clip]["weighted"]["f1"], flush=True)
    official = sum(report["clips"][c]["official"]["f1"] for c in base.TRAIN) / len(base.TRAIN)
    weighted = sum(report["clips"][c]["weighted"]["f1"] for c in base.TRAIN) / len(base.TRAIN)
    report["selected"] = "weighted" if weighted > official else "official"
    print("selected", report["selected"], flush=True)
    if report["selected"] == "weighted":
        for clip in base.CHECK:
            report["clips"][clip] = run_clip(infer, clip)
            print(clip, report["clips"][clip]["official"]["f1"], report["clips"][clip]["weighted"]["f1"], flush=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
