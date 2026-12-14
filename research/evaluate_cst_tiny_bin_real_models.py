"""Decompose the author's first size bin with its released tracker predictions."""

import hashlib
import json
import runpy
import zipfile
from pathlib import Path

import numpy as np

from evaluate_cst_scene_weight_2026_09_23 import author_rect_iou, read_rows


HERE = Path(__file__).parent
SOURCE = Path(r"local/data/public_data/official_baselines/CST-Anti-UAV")
PREDICTIONS = Path(r"local/data/public_data/CST-AntiUAV/CST_official_tracking_results_download.zip")
PREVIOUS = HERE / "cst_scene_weight_eval_2026-09-23.json"
OUT = HERE / "cst_tiny_bin_real_models_2026-09-27.json"


def main():
    labels = {p.stem: read_rows(p.read_bytes()) for p in (SOURCE / "annos/test").glob("*.txt")}
    assert len(labels) == 60
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    prior = {x["tracker"]: x for x in previous["trackers"]}
    trackers = runpy.run_path(str(SOURCE / "utils/trackers.py"))["CST_Trackers"]
    frame_counts = {}
    masks = {}
    for name, gt in labels.items():
        visible = (gt[:, 2] > 0) & (gt[:, 3] > 0)
        tiny = np.hypot(gt[:, 2], gt[:, 3]) < 10
        masks[name] = {"mixed": tiny, "visible": tiny & visible, "absent": tiny & ~visible}
        frame_counts[name] = {key: int(mask.sum()) for key, mask in masks[name].items()}
        frame_counts[name]["valid_box_invalid_official_iou"] = int(
            (visible & ~(gt > 0).all(axis=1)).sum())
    assert sum(x["mixed"] for x in frame_counts.values()) == 23279
    assert sum(x["visible"] for x in frame_counts.values()) == 10354
    assert sum(x["absent"] for x in frame_counts.values()) == 12925

    rows = []
    with zipfile.ZipFile(PREDICTIONS) as archive:
        entries = set(archive.namelist())
        for tracker in trackers:
            rel = tracker["path"].replace("\\", "/").split("TrainedCST/", 1)[1]
            folder = "TrainedCST/TrainedCST/" + rel + "/"
            if any(folder + name + ".txt" not in entries for name in labels):
                continue
            per_video = {}
            for name, gt in labels.items():
                pred = read_rows(archive.read(folder + name + ".txt"))
                assert pred.shape == gt.shape
                pred[0] = gt[0]  # The author's OPE initialization.
                iou = author_rect_iou(pred, gt)
                curve = iou[:, None] > np.linspace(0, 1, 21)[None, :]
                official = float(curve.mean())
                assert abs(official - prior[tracker["name"]]["per_video"][name]["official_success"]) < 1e-12
                per_video[name] = {key: float(curve[mask].mean()) if mask.any() else None
                                   for key, mask in masks[name].items()}
            macro = {key: float(np.mean([v[key] for v in per_video.values() if v[key] is not None]))
                     for key in ("mixed", "visible", "absent")}
            rows.append({"tracker": tracker["name"], "video_macro": macro,
                         "per_video": per_video})
    assert len(rows) == 21
    for key in ("mixed", "visible", "absent"):
        for rank, row in enumerate(sorted(rows, key=lambda r: (-r["video_macro"][key], r["tracker"])), 1):
            row["ranks"] = row.get("ranks", {})
            row["ranks"][key] = rank
    result = {"protocol": "CST_TINY_BIN_REAL_MODEL_FREEZE_2026-09-27.md",
              "prediction_sha256": previous["prediction_archive_sha256"],
              "gt_sha256": {name: hashlib.sha256((SOURCE / "annos/test" / (name + ".txt")).read_bytes()).hexdigest()
                            for name in sorted(labels)},
              "frame_counts": {key: sum(v[key] for v in frame_counts.values()) for key in next(iter(frame_counts.values()))},
              "eligible_videos": {key: sum(v[key] > 0 for v in frame_counts.values())
                                  for key in ("mixed", "visible", "absent")},
              "trackers": sorted(rows, key=lambda r: r["ranks"]["mixed"])}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"frame_counts": result["frame_counts"],
                      "eligible_videos": result["eligible_videos"],
                      "top": {key: [(r["tracker"], r["ranks"][key], round(r["video_macro"][key], 4))
                                    for r in sorted(rows, key=lambda x: x["ranks"][key])[:8]]
                              for key in ("mixed", "visible", "absent")}}, indent=2))


if __name__ == "__main__":
    main()
