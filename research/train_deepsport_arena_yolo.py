"""One fixed source-disjoint YOLO11n basketball ball training run."""

import hashlib
import json
from pathlib import Path

from ultralytics import YOLO, __version__ as ultralytics_version


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(r"local/data/experiments/DEEPSPORT_ARENA_SUPERVISED_V1/dataset")
MANIFEST_SHA = "a9b4dff1c8872320a0382c7dfaace6773e403e40b3ca66cfedaa94ffa236a2b2"
WEIGHTS = ROOT / "yolo11n.pt"
WEIGHTS_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
PROJECT = Path(r"local/data/experiments/DEEPSPORT_ARENA_SUPERVISED_V1/training")
NAME = "yolo11n_1280_adamw_seed42"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if sha256(DATASET / "manifest.json") != MANIFEST_SHA or sha256(WEIGHTS) != WEIGHTS_SHA:
        raise ValueError("input manifest or initial weights changed")
    manifest = json.loads((DATASET / "manifest.json").read_text())
    if manifest["counts"]["train"]["images"] != 93 or manifest["counts"]["val"]["images"] != 30:
        raise ValueError("source-isolated denominator changed")
    if (PROJECT / NAME).exists():
        raise FileExistsError(f"training run already exists: {PROJECT / NAME}")
    print({"ultralytics": ultralytics_version, "train": manifest["counts"]["train"],
           "val": manifest["counts"]["val"], "project": str(PROJECT / NAME)}, flush=True)
    model = YOLO(str(WEIGHTS))
    model.train(data=str(DATASET / "data.yaml"), epochs=50, imgsz=1280, batch=2,
                optimizer="AdamW", lr0=0.001, lrf=0.01, patience=50,
                seed=42, deterministic=True, device=0, workers=0, amp=True,
                plots=False, project=str(PROJECT), name=NAME, exist_ok=False, verbose=False)
    best = PROJECT / NAME / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(best)
    summary = {"training_run": str(PROJECT / NAME), "best_weights": str(best),
               "best_sha256": sha256(best), "ultralytics": ultralytics_version,
               "training_selection": "best epoch selected by val set's Ultralytics fitness, no test images"}
    (PROJECT / NAME / "research_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
