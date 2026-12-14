"""Re-score all complete author-released CST trackers under frozen video/scene weighting."""

import hashlib
import io
import json
import runpy
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(r"local/data/public_data/official_baselines/CST-Anti-UAV")
ZIP = Path(r"local/data/public_data/CST-AntiUAV/CST_official_tracking_results_download.zip")
OUT = Path(__file__).with_name("cst_scene_weight_eval_2026-09-23.json")


def read_rows(raw):
    text = raw.decode("utf-8-sig").strip()
    if text.startswith("{"):
        return np.asarray([row if len(row) == 4 else [0, 0, 0, 0]
                           for row in json.loads(text)["res"]], dtype=float)
    return np.atleast_2d(np.loadtxt(io.StringIO(text.replace(",", " ")), dtype=float))


def mean(values):
    return float(np.mean(list(values)))


def author_rect_iou(pred, gt):
    left = np.maximum(pred[:, :2], gt[:, :2])
    right = np.minimum(pred[:, :2] + pred[:, 2:], gt[:, :2] + gt[:, 2:])
    inter = np.prod(np.maximum(right - left, 0), axis=1)
    union = np.prod(pred[:, 2:], axis=1) + np.prod(gt[:, 2:], axis=1) - inter
    iou = np.clip(inter / (union + np.finfo(float).eps), 0, 1)
    iou[np.sum(gt > 0, axis=1) != 4] = -1
    iou[np.all(pred == 0, axis=1) & np.all(gt == 0, axis=1)] = 1
    return iou


def main():
    assert np.allclose(author_rect_iou(np.array([[1., 1., 2., 2.], [0, 0, 0, 0]]),
                                       np.array([[1., 1., 2., 2.], [0, 0, 0, 0]])), [1, 1])
    trackers = runpy.run_path(str(ROOT / "utils/trackers.py"))["CST_Trackers"]
    labels = {p.stem: read_rows(p.read_bytes()) for p in (ROOT / "annos/test").glob("*.txt")}
    assert len(trackers) == 23 and len(labels) == 60
    for gt in labels.values():
        assert gt.ndim == 2 and gt.shape[1] == 4
    scenes = {name: name.rsplit("_", 1)[0] for name in labels}
    assert len(set(scenes.values())) == 6
    score_rows = []
    unavailable = []
    with zipfile.ZipFile(ZIP) as archive:
        entries = set(archive.namelist())
        for tracker in trackers:
            rel = tracker["path"].replace("\\", "/").split("TrainedCST/", 1)[1]
            folder = "TrainedCST/TrainedCST/" + rel + "/"
            missing = sorted(name for name in labels if folder + name + ".txt" not in entries)
            if missing:
                unavailable.append({"tracker": tracker["name"], "missing_videos": len(missing)})
                continue
            per_video = {}
            for name, gt in labels.items():
                pred = read_rows(archive.read(folder + name + ".txt"))
                assert pred.shape == gt.shape, (tracker["name"], name, pred.shape, gt.shape)
                pred[0] = gt[0]  # Author OPE protocol initializes with the ground-truth first frame.
                iou = author_rect_iou(pred, gt)
                curve = iou[:, None] > np.linspace(0, 1, 21)[None, :]
                visible = (gt[:, 2] > 0) & (gt[:, 3] > 0)
                per_video[name] = {"official_success": float(curve.mean()),
                                   "visible_box_success": float(curve[visible].mean()),
                                   "visible_frames": int(visible.sum()), "frames": len(gt)}
            by_scene = defaultdict(list)
            for name, video in per_video.items():
                by_scene[scenes[name]].append(video["official_success"])
            score_rows.append({"tracker": tracker["name"],
                               "video_macro": mean(v["official_success"] for v in per_video.values()),
                               "scene_macro": mean(mean(x) for x in by_scene.values()),
                               "visible_video_macro": mean(v["visible_box_success"] for v in per_video.values()),
                               "per_video": per_video})
    assert len(score_rows) == 21 and {x["tracker"] for x in unavailable} == {"STFTrack", "ARTrackV2"}
    for metric in ("video_macro", "scene_macro", "visible_video_macro"):
        for rank, row in enumerate(sorted(score_rows, key=lambda r: (-r[metric], r["tracker"])), 1):
            row[metric + "_rank"] = rank
    result = {"protocol": "cst_scene_weight_eval_freeze_2026-09-23.json",
              "prediction_archive_sha256": hashlib.sha256(ZIP.read_bytes()).hexdigest(),
              "source": "https://github.com/PCwenyue/CST-Anti-UAV",
              "ground_truth": "author repo annos/test/*.txt; official OPE rect_iou and 21 IoU thresholds",
              "scene_prefix_is_not_capture_id": True,
              "videos": len(labels), "scene_counts": {g: list(scenes.values()).count(g) for g in sorted(set(scenes.values()))},
              "missing_from_archive": unavailable,
              "trackers": sorted(score_rows, key=lambda r: r["video_macro_rank"])}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for metric in ("video_macro", "scene_macro", "visible_video_macro"):
        print(metric, [(r["tracker"], round(r[metric], 4)) for r in
                       sorted(score_rows, key=lambda r: r[metric], reverse=True)[:8]])
    print("missing", unavailable)


if __name__ == "__main__":
    main()
