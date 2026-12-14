"""Three frozen full-frame ball detectors on sealed TrackID3x3 human centers."""

import hashlib
import json
import math
from pathlib import Path

import cv2
from ultralytics import YOLO

from evaluate_batch29_external_ball_detectors import MODELS


HERE = Path(__file__).resolve().parent
GT_PATH = HERE / "TRACKID3X3_TWO_GAME_SEVEN_SHOT_HUMAN_GT_V1.json"
GT_SHA256 = "8a0a8adb060c9c9f9429d905b8f19a5e66b71c30bd3fdf76219b14af5736977d"
VIDEO_ROOT = Path(r"local/data/public_data/trackid3x3_video/Outdoor")
OUTPUT = HERE / "TRACKID3X3_TWO_GAME_BALL_DETECTOR_SCORE_2026-09-21.json"
THRESHOLDS = (0.05, 0.15, 0.25)
TOLERANCES = (15, 30, 50)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(rows, threshold, tolerance):
    def top_hit(row):
        candidates = [box for box in row["boxes"] if box["confidence"] >= threshold]
        return bool(candidates and math.dist(row["center_xy"], candidates[0]["center_xy"]) <= tolerance)

    def any_hit(row):
        return any(box["confidence"] >= threshold and
                   math.dist(row["center_xy"], box["center_xy"]) <= tolerance for box in row["boxes"])

    events = {(row["game"], row["source_marker_frame"]) for row in rows}
    release = [row for row in rows if row["offset"] == 0]
    return {
        "frames": len(rows),
        "frames_with_candidate": sum(any(box["confidence"] >= threshold for box in row["boxes"]) for row in rows),
        "top1_hits": sum(map(top_hit, rows)),
        "any_candidate_hits": sum(map(any_hit, rows)),
        "release_reference_frames": len(release),
        "release_reference_top1_hits": sum(map(top_hit, release)),
        "events": len(events),
        "all_four_top1_chains": sum(all(top_hit(row) for row in rows if
                                          (row["game"], row["source_marker_frame"]) == event)
                                    for event in events),
        "all_four_any_candidate_chains": sum(all(any_hit(row) for row in rows if
                                                   (row["game"], row["source_marker_frame"]) == event)
                                             for event in events),
    }


def main():
    if sha256(GT_PATH) != GT_SHA256:
        raise ValueError("human GT changed after prefreeze")
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    if len(gt["events"]) != 7 or sum(len(event["ball_samples"]) for event in gt["events"]) != 28:
        raise ValueError("GT denominator changed")
    for game, metadata in gt["videos"].items():
        video = VIDEO_ROOT / f"{game}.MOV"
        if sha256(video) != metadata["sha256"]:
            raise ValueError(f"source video changed: {game}")
    result = {
        "protocol": {
            "gt_sha256": GT_SHA256,
            "prefreeze": "TRACKID3X3_TWO_GAME_BALL_DETECTOR_EVAL_PREFREEZE_2026-09-21.md",
            "thresholds": THRESHOLDS,
            "primary_threshold": 0.15,
            "tolerances_px": TOLERANCES,
            "primary_tolerance_px": 30,
            "task": "oracle-frame ball localization only",
        },
        "models": {},
    }
    for name, (weights, class_id, size, expected_sha) in MODELS.items():
        if sha256(weights) != expected_sha:
            raise ValueError(f"weight changed: {name}")
        model = YOLO(str(weights))
        if name == "ebard_yolov8n" and model.names[class_id] != "basketball":
            raise ValueError("E-BARD basketball class changed")
        rows = []
        for event in gt["events"]:
            video = VIDEO_ROOT / f"{event['game']}.MOV"
            if not video.is_file():
                raise FileNotFoundError(video)
            cap = cv2.VideoCapture(str(video))
            for sample in event["ball_samples"]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, sample["video_index"])
                ok, frame = cap.read()
                if not ok or frame.shape[:2] != (2160, 3840):
                    raise RuntimeError((video, sample["video_index"], "decode failed"))
                prediction = model.predict(frame, imgsz=size, conf=0.05, classes=[class_id],
                                           device=0, verbose=False)[0]
                boxes = []
                for box in prediction.boxes:
                    x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                    boxes.append({
                        "confidence": float(box.conf[0]),
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "center_xy": [(x1 + x2) / 2, (y1 + y2) / 2],
                    })
                rows.append({
                    "game": event["game"],
                    "source_marker_frame": event["source_marker_frame"],
                    "source_outcome": event["source_outcome"],
                    "offset": sample["offset"],
                    "video_index": sample["video_index"],
                    "center_xy": sample["center_xy"],
                    "boxes": sorted(boxes, key=lambda item: -item["confidence"]),
                })
            cap.release()
        scores = {
            str(threshold): {
                str(tolerance): {
                    "overall": summarize(rows, threshold, tolerance),
                    "by_game": {game: summarize([row for row in rows if row["game"] == game],
                                               threshold, tolerance)
                                for game in sorted({row["game"] for row in rows})},
                }
                for tolerance in TOLERANCES
            }
            for threshold in THRESHOLDS
        }
        result["models"][name] = {
            "weight_path": str(weights),
            "weight_sha256": expected_sha,
            "class_id": class_id,
            "imgsz": size,
            "predictions": rows,
            "scores": scores,
        }
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(name, json.dumps(scores["0.15"]["30"]["overall"]), flush=True)


if __name__ == "__main__":
    main()
