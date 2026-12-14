"""Evaluate frozen public-data detector on previously audited long-gap endpoints."""

import collections
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ARCHIVE = Path(r"local/data/public_data/VT-Tiny-MOT/VT-Tiny-MOT.zip")
MODEL = Path(r"local/data/public_data/vt_tiny_fast_detector_v1/runs"
             r"\yolo11n_rgb_ir_seed42_singleworker\weights\best.pt")
EVENTS = Path(__file__).with_name("vt_tiny_long_gap_competition_2026-09-23.json")
OUT = Path(__file__).with_name("vt_tiny_fast_detector_gap_eval_2026-09-23.json")
SEEN_STEMS = {"DJI_0028", "DJI_0030", "DJI_0032", "DJI_0051",
              "DJI_0257", "DJI_0277", "DJI_0307", "DJI_0309"}


def frame_maps(archive, modality):
    doc = json.loads(archive.read(f"VT-Tiny-MOT/annotations/instances_{modality}_test2017.json"))
    images = {(item["file_name"].split("/")[0], item["mot_frame_id"]): item
              for item in doc["images"]}
    by_id = {item["id"]: item for item in doc["images"]}
    annotations = {(by_id[item["image_id"]]["file_name"].split("/")[0],
                    by_id[item["image_id"]]["mot_frame_id"], item["track_id"]): item
                   for item in doc["annotations"]}
    return images, annotations


events = json.loads(EVENTS.read_text(encoding="utf-8"))["test"]["events"]
model = YOLO(str(MODEL))
results = []
with zipfile.ZipFile(ARCHIVE) as archive:
    maps = {mod: frame_maps(archive, mod) for mod in ("00", "01")}
    wanted = sorted({(e["video"], e["frame"], mod) for e in events for mod in ("00", "01")})
    predictions = {}
    for video, frame, mod in wanted:
        image = maps[mod][0][video, frame]
        raw = archive.read(f"VT-Tiny-MOT/test2017/{image['file_name']}")
        pixels = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise RuntimeError(f"cannot decode {video} {frame} {mod}")
        pred = model.predict(pixels, imgsz=960, conf=0.01, iou=0.7,
                             max_det=300, device=0, verbose=False)[0]
        predictions[video, frame, mod] = [(int(b.cls.item()), float(b.conf.item()),
                                            tuple(map(float, b.xyxy[0].tolist())))
                                           for b in pred.boxes]
    for event in events:
        row = {"video": event["video"], "stem": event["stem"],
               "frame": event["frame"], "track": event["track"],
               "unseen_stem": event["stem"] not in SEEN_STEMS,
               "fixed_shift_competition": event["competitor_closer_than_true"],
               "strong_competition": (event["true_distance"]-
                                      event["nearest_competitor"] > 4)}
        for mod in ("00", "01"):
            truth = maps[mod][1][event["video"], event["frame"], event["track"]]
            x, y, w, h = truth["bbox"]
            gt_center = (x+w/2, y+h/2)
            candidates = [box for cls, conf, box in predictions[event["video"], event["frame"], mod]
                          if cls == truth["category_id"]]
            distances = [float(np.hypot((box[0]+box[2])/2-gt_center[0],
                                        (box[1]+box[3])/2-gt_center[1])) for box in candidates]
            any_distances = [float(np.hypot((box[0]+box[2])/2-gt_center[0],
                                            (box[1]+box[3])/2-gt_center[1]))
                             for _, _, box in predictions[event["video"], event["frame"], mod]]
            row[mod] = {"candidate_count": len(candidates),
                        "nearest_center_distance": min(distances) if distances else None,
                        "hit4": any(d <= 4 for d in distances),
                        "hit8": any(d <= 8 for d in distances),
                        "hit8_any_class": any(d <= 8 for d in any_distances)}
        results.append(row)


def summarize(rows):
    return {"events": len(rows), "stems": len({row["stem"] for row in rows}),
            "stems_both_hit8": len({row["stem"] for row in rows
                                    if row["00"]["hit8"] and row["01"]["hit8"]}),
            "RGB_hit8": sum(row["00"]["hit8"] for row in rows),
            "IR_hit8": sum(row["01"]["hit8"] for row in rows),
            "both_hit8": sum(row["00"]["hit8"] and row["01"]["hit8"] for row in rows),
            "both_hit8_any_class": sum(row["00"]["hit8_any_class"] and
                                       row["01"]["hit8_any_class"] for row in rows),
            "either_hit8": sum(row["00"]["hit8"] or row["01"]["hit8"] for row in rows)}


output = {"protocol": "Fixed conf=.01, same-class nearest predicted center <=8px;"
          " test-only once after train-stem validation; diagnostic detector capacity,"
          " not tracker gain. No GT was used to generate predictions.",
          "model": str(MODEL),
          "all": summarize(results),
          "stem_disjoint": summarize([r for r in results if r["unseen_stem"]]),
          "fixed_shift_hard": summarize([r for r in results if r["fixed_shift_competition"]]),
          "strong_competition_stem_disjoint": summarize(
              [r for r in results if r["unseen_stem"] and r["strong_competition"]]),
          "events": results}
OUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: output[k] for k in ("all", "stem_disjoint", "fixed_shift_hard",
                                          "strong_competition_stem_disjoint")}, indent=2))
