"""One public DeepSport arena holdout pilot with frozen COCO/fine-tuned comparison."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from ultralytics import YOLO


HERE = Path(__file__).parent
FREEZE = HERE / "deepsport_arena_cv_pilot_freeze_2026-09-23.json"
SOURCE = Path(r"local/data/experiments/DEEPSPORT_ARENA_SUPERVISED_V1/dataset")
OUT = Path(r"local/data/experiments/DEEPSPORT_ARENA_CV_PILOT_20260923")
WEIGHTS = HERE.parent / "yolo11n.pt"
RESULT = HERE / "deepsport_arena_cv_pilot_2026-09-23.json"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def filename(row):
    arena, game, camera_time = row["key"].split("/")
    return f"{arena}_{game}_{camera_time.replace('camcourt', 'cam')}.png"


def prepare():
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    source = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    heldout = set(freeze["heldout_arenas"])
    assert heldout == {"KS-FR-NANTES", "KS-FR-LEMANS", "KS-FR-GRAVELINES"}
    assert all(row["split"] == "train" for row in source["rows"] if row["arena"] in heldout)
    assert not OUT.exists()
    mapped = []
    for row in source["rows"]:
        split = "test" if row["arena"] in heldout else row["split"]
        name = filename(row)
        for kind, suffix in (("images", ".png"), ("labels", ".txt")):
            src = SOURCE / kind / row["split"] / name.replace(".png", suffix)
            dst = OUT / "dataset" / kind / split / name.replace(".png", suffix)
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
        mapped.append({**row, "pilot_split": split, "filename": name})
    counts = {split: {"images": sum(r["pilot_split"] == split for r in mapped),
                      "visible": sum(r["pilot_split"] == split and r["visible"] for r in mapped)}
              for split in ("train", "val", "test")}
    assert counts["test"]["images"] == 47 and counts["train"]["images"] == 46
    dataset = OUT / "dataset"
    (dataset / "data.yaml").write_text(f"path: {dataset.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: ball\n", encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({"freeze_sha256": sha(FREEZE),
                                                     "source_manifest_sha256": sha(SOURCE / "manifest.json"),
                                                     "counts": counts, "rows": mapped}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts))


def train():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["freeze_sha256"] == sha(FREEZE)
    assert sha(WEIGHTS) == "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
    run = OUT / "training" / "yolo11n_1280_adamw_seed42"
    assert not run.exists()
    YOLO(str(WEIGHTS)).train(data=str(OUT / "dataset/data.yaml"), epochs=20, imgsz=1280,
                             batch=2, optimizer="AdamW", lr0=0.001, lrf=0.01, patience=20,
                             seed=42, deterministic=True, device=0, workers=0, amp=True,
                             plots=False, project=str(OUT / "training"), name=run.name,
                             exist_ok=False, verbose=False)
    best = run / "weights/best.pt"
    assert best.exists()
    (OUT / "training_summary.json").write_text(json.dumps({"best": str(best), "sha256": sha(best)}, indent=2) + "\n")
    print("best", sha(best))


def score():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT / "training_summary.json").read_text(encoding="utf-8"))
    assert sha(Path(summary["best"])) == summary["sha256"]
    models = {"coco": (YOLO(str(WEIGHTS)), 32), "arena_finetune": (YOLO(summary["best"]), 0)}
    rows = [row for row in manifest["rows"] if row["pilot_split"] == "test"]
    results = []
    for row in rows:
        entry = {"arena": row["arena"], "key": row["key"], "visible": row["visible"]}
        path = OUT / "dataset/images/test" / row["filename"]
        for name, (model, class_id) in models.items():
            prediction = model.predict(str(path), imgsz=1280, conf=0.15, classes=[class_id],
                                       device=0, verbose=False)[0]
            boxes = prediction.boxes
            if len(boxes):
                best = int(np.argmax(boxes.conf.cpu().numpy()))
                center = boxes.xywh[best, :2].cpu().numpy()
                error = float(np.linalg.norm(center - row["center_xy"])) if row["visible"] else None
            else:
                error = None
            entry[name] = {"candidate": bool(len(boxes)), "error_px": error,
                           "hit_10px": bool(error is not None and error <= 10)}
        results.append(entry)
    by_arena = defaultdict(list)
    for row in results:
        by_arena[row["arena"]].append(row)
    aggregate = {}
    for name in models:
        per_arena = {arena: {"visible": sum(r["visible"] for r in group),
                             "hit_10px": sum(r[name]["hit_10px"] for r in group),
                             "invisible": sum(not r["visible"] for r in group),
                             "invisible_false_positive": sum(not r["visible"] and r[name]["candidate"] for r in group)}
                     for arena, group in by_arena.items()}
        aggregate[name] = {"per_arena": per_arena,
                           "visible_total": sum(r["visible"] for r in results),
                           "hits_total": sum(r[name]["hit_10px"] for r in results),
                           "arena_macro_recall": float(np.mean([v["hit_10px"] / v["visible"]
                                                                for v in per_arena.values()]))}
    RESULT.write_text(json.dumps({"freeze_sha256": sha(FREEZE), "manifest_sha256": sha(OUT / "manifest.json"),
                                  "fine_tuned_sha256": summary["sha256"], "results": results,
                                  "aggregate": aggregate}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "train", "score"))
    stage = parser.parse_args().stage
    {"prepare": prepare, "train": train, "score": score}[stage]()
