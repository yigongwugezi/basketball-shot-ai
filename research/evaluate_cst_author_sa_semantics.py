"""Check CST test label semantics and reproduce the author's video-level SA."""

import json
import runpy
import zipfile
from pathlib import Path

import numpy as np

from evaluate_cst_scene_weight_2026_09_23 import ROOT, ZIP, read_rows


LABELS = Path(r"local/data/public_data/CST-AntiUAV/cst_test_label_extract_2026_09_27/CST-AntiUAV/CST-AntiUAV/test")
OUT = Path(__file__).with_name("cst_author_sa_semantics_2026-09-27.json")


def iou(pred, gt):
    left = np.maximum(pred[:, :2], gt[:, :2])
    right = np.minimum(pred[:, :2] + pred[:, 2:], gt[:, :2] + gt[:, 2:])
    intersection = np.prod(np.maximum(right - left, 0), axis=1)
    union = np.prod(pred[:, 2:], axis=1) + np.prod(gt[:, 2:], axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros(len(gt)), where=union > 0)


def main():
    assert np.allclose(iou(np.array([[0., 0., 2., 2.]]), np.array([[0., 0., 2., 2.]])), [1])
    assert np.allclose(iou(np.array([[0., 0., 2., 2.]]), np.array([[5., 5., 2., 2.]])), [0])
    labels = {}
    for path in LABELS.glob("*/IR_label.json"):
        name = path.parent.name
        data = json.loads(path.read_text())
        gt = np.asarray(data["gt"], dtype=float)
        exist = np.asarray(data["exist"], dtype=bool)
        assert np.array_equal(gt, read_rows((ROOT / "annos/test" / f"{name}.txt").read_bytes()))
        assert np.array_equal(exist, (gt[:, 2] > 0) & (gt[:, 3] > 0))
        att = np.loadtxt(ROOT / "annos/test/att" / f"{name}.txt", delimiter=",")
        frame_ts = np.asarray(data.get("SIZE", [])) == 1 if "SIZE" in data else np.asarray(data["TS"]) == 1
        assert np.array_equal(frame_ts, exist & (np.hypot(gt[:, 2], gt[:, 3]) < 10))
        labels[name] = (gt, exist, bool(att[7] > 0), frame_ts)
    assert len(labels) == 60
    trackers = runpy.run_path(str(ROOT / "utils/trackers.py"))["CST_Trackers"]
    rows = []
    with zipfile.ZipFile(ZIP) as archive:
        entries = set(archive.namelist())
        for tracker in trackers:
            rel = tracker["path"].replace("\\", "/").split("TrainedCST/", 1)[1]
            folder = "TrainedCST/TrainedCST/" + rel + "/"
            if any(folder + name + ".txt" not in entries for name in labels):
                continue
            assert tracker["mode"] == 1
            videos = {}
            ts_scores = []
            for name, (gt, exist, ts, frame_ts) in labels.items():
                pred = read_rows(archive.read(folder + name + ".txt"))
                assert pred.shape == gt.shape
                score = np.zeros(len(gt))  # Four-number predictions are never an empty-list rejection.
                score[exist] = iou(pred[exist], gt[exist])
                assert not np.any(exist & (gt.sum(axis=1) == 0))
                tiny = np.hypot(gt[:, 2], gt[:, 3]) < 10
                ts_scores.extend(score[frame_ts].tolist())
                videos[name] = {"sa": float(score.mean()),
                                "frame_tiny_sa": float(score[tiny].mean()) if tiny.any() else None,
                                "frame_visible_tiny_sa": float(score[tiny & exist].mean()) if (tiny & exist).any() else None,
                                "tiny_size_video": ts}
            rows.append({"tracker": tracker["name"], "all_video_sa": float(np.mean([v["sa"] for v in videos.values()])),
                         "ts_attribute_sa": float(np.mean([v["sa"] for v in videos.values() if v["tiny_size_video"]])),
                         "frame_ts_sa": float(np.mean(ts_scores)),
                         "per_video": videos})
    assert len(rows) == 21
    result = {"video_count": len(labels), "ts_attribute_videos": sum(x[2] for x in labels.values()),
              "frames": sum(len(x[0]) for x in labels.values()),
              "absent_frames": int(sum((~x[1]).sum() for x in labels.values())),
              "frame_ts_count": int(sum(x[3].sum() for x in labels.values())),
              "trackers": sorted(rows, key=lambda r: -r["ts_attribute_sa"])}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"video_count": result["video_count"], "ts_attribute_videos": result["ts_attribute_videos"],
                      "top_ts": [(r["tracker"], round(r["ts_attribute_sa"], 4)) for r in result["trackers"][:8]],
                      "frame_ts": [(r["tracker"], round(r["frame_ts_sa"], 4)) for r in sorted(rows, key=lambda r: -r["frame_ts_sa"])[:8]],
                      "PrDiMP": next(r for r in rows if r["tracker"] == "PrDiMP")["frame_ts_sa"]}, indent=2))


if __name__ == "__main__":
    main()
