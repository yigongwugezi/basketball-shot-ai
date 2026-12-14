"""Frozen new-game CAEN supplement for the validation-selected arena model."""

import json
from pathlib import Path

from ultralytics import YOLO

from evaluate_deepsport_arena_trained_holdout import RUN, sha256, summary
from evaluate_deepsportradar_caen_detectors import METADATA, ROOT, samples


HERE = Path(__file__).parent
HASHES = HERE / "DEEPSPORTRADAR_CAEN24547_LOCAL_FILE_HASHES_2026-09-21.json"
METADATA_SHA = "6925c37a4981e0262293ba9b1beec22d4c370234eb8a832c13c4d8ce8b8b003d"
WEIGHTS_SHA = "2da01f65377ca453560b35e09f4bbcb0122cec6085160744410c61febe10b64b"
OUTPUT = HERE / "DEEPSPORT_ARENA_TRAINED_NEW_CAEN_SCORE_2026-09-21.json"
THRESHOLDS = (.05, .15, .25)


def main():
    if sha256(METADATA) != METADATA_SHA:
        raise ValueError("DeepSportRadar metadata changed")
    manifest = json.loads(HASHES.read_text())
    if len(manifest["files"]) != 20:
        raise ValueError("new-game source inventory changed")
    for entry in manifest["files"]:
        path = ROOT / entry["name"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"new-game file changed: {path}")
    weight = RUN / "weights" / "best.pt"
    training = json.loads((RUN / "research_summary.json").read_text())
    if sha256(weight) != WEIGHTS_SHA or training["best_sha256"] != WEIGHTS_SHA:
        raise ValueError("selected checkpoint changed")
    model = YOLO(str(weight))
    rows = []
    for row in samples():
        output = model.predict(row["image"], imgsz=1280, conf=.05, classes=[0],
                               device=0, verbose=False)[0]
        boxes = []
        for box in output.boxes:
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            boxes.append({"confidence": float(box.conf[0]),
                          "center": [(x1+x2)/2, (y1+y2)/2],
                          "bbox": [x1, y1, x2, y2]})
        rows.append({"key": row["key"], "arena": "KS-FR-CAEN",
                     "visible": row["visible"], "gt": row["gt"],
                     "boxes": sorted(boxes, key=lambda item: -item["confidence"])})
    result = {"protocol": {"source": "DeepSportRadar v4 new CAEN game 24547",
                           "image": "annotated camera full *_0.png", "imgsz": 1280,
                           "confidence_floor": .05, "thresholds": THRESHOLDS,
                           "primary_threshold": .15, "pixel_tolerances": [10, 20],
                           "no_test_tuning": True},
              "metadata_sha256": METADATA_SHA, "weights_sha256": WEIGHTS_SHA,
              "scores": {str(t): summary(rows, t) for t in THRESHOLDS},
              "predictions": rows}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({t: result["scores"][t]["totals"] for t in result["scores"]}, indent=2))


if __name__ == "__main__":
    main()
