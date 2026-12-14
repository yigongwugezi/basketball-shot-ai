#!/usr/bin/env python3
"""Prepare a compact, source-balanced release identity GT pack from Batch29."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_p_eye_01_canonical import review_page


OFFSETS = (-2, 0, 2, 4, 6)
TRAIN_EVENTS_PER_SOURCE = 1
DEV_EVENTS_PER_SOURCE = 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_events(rows: list[dict]) -> list[dict]:
    eligible = [row for row in rows if row.get("release_in_clip") is True]
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in eligible:
        grouped[(row["split"], row["source_group"])].append(row)
    selected = []
    for (split, source), group in sorted(grouped.items()):
        if split == "train":
            # Prefer one challenging but still human-observable event per training source.
            ranked = sorted(group, key=lambda row: (row["ball_observability"] != "PARTIAL", row["review_index"]))
            selected.extend(ranked[:TRAIN_EVENTS_PER_SOURCE])
        elif split == "development":
            selected.extend(sorted(group, key=lambda row: row["review_index"])[:DEV_EVENTS_PER_SOURCE])
    train_sources = {row["source_group"] for row in selected if row["split"] == "train"}
    dev_sources = {row["source_group"] for row in selected if row["split"] == "development"}
    if len(train_sources) != 13 or len(dev_sources) != 2 or len(selected) != 21:
        raise ValueError(
            f"Unexpected selection: {len(selected)} events, {len(train_sources)} train sources, {len(dev_sources)} dev sources"
        )
    return selected


def decode_video(path: Path) -> tuple[list, float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames or fps <= 0:
        raise RuntimeError(f"Cannot decode {path}")
    return frames, fps


def write_context(frames: list, target: int, path: Path) -> None:
    images = []
    for index in range(max(0, target - 4), min(len(frames), target + 5)):
        image = frames[index]
        height = 150
        image = cv2.resize(image, (round(image.shape[1] * height / image.shape[0]), height))
        color = (0, 255, 255) if index == target else (255, 255, 255)
        cv2.putText(image, f"f{index}" + (" TARGET" if index == target else ""), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2)
        images.append(image)
    if not cv2.imwrite(str(path), cv2.hconcat(images), [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-labels", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = json.loads(args.release_labels.read_text(encoding="utf-8"))
    selected = choose_events(labels)

    args.output.mkdir(parents=True, exist_ok=False)
    frames_dir, contexts_dir = args.output / "frames", args.output / "contexts"
    frames_dir.mkdir()
    contexts_dir.mkdir()
    review_rows, event_manifest = [], []
    for event_index, event in enumerate(selected, start=1):
        video = args.pilot_root / event["video"]
        frames, fps = decode_video(video)
        release_frame = round(float(event["release_time_in_clip_s"]) * fps)
        targets = [release_frame + offset for offset in OFFSETS]
        if min(targets) < 0 or max(targets) >= len(frames):
            raise ValueError(f"Release window outside clip for {event['clip_id']}: {targets}, n={len(frames)}")
        event_rows = []
        for offset, frame_index in zip(OFFSETS, targets):
            annotation_id = f"E{event_index:02d}_{event['clip_id']}__r{offset:+03d}_f{frame_index:04d}"
            image_path = frames_dir / f"{annotation_id}.jpg"
            context_path = contexts_dir / f"{annotation_id}.jpg"
            if not cv2.imwrite(str(image_path), frames[frame_index], [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise RuntimeError(image_path)
            write_context(frames, frame_index, context_path)
            review_rows.append(
                {
                    "annotation_id": annotation_id,
                    "event_index": event_index,
                    "clip_id": event["clip_id"],
                    "source_group": event["source_group"],
                    "split": event["split"],
                    "frame_index": frame_index,
                    "release_frame_index": release_frame,
                    "relative_to_release_frames": offset,
                    "timestamp_s": frame_index / fps,
                    "image": f"frames/{image_path.name}",
                    "context_image": f"contexts/{context_path.name}",
                    "review_status": "TODO",
                    "ball_visible": None,
                    "gt_bbox_xyxy": None,
                    "gt_center_xy": None,
                    "gt_apparent_diameter_px": None,
                    "occluded": None,
                    "ambiguous": None,
                    "temporally_inferred_present": None,
                    "near_hand": None,
                    "free_flight": None,
                    "near_rim": None,
                    "notes": "",
                    "preannotation_non_gt": {"status": "NOT_RUN_NOT_SHOWN", "detections": []},
                }
            )
            event_rows.append(frame_index)
        event_manifest.append(
            {
                "event_index": event_index,
                "clip_id": event["clip_id"],
                "source_group": event["source_group"],
                "split": event["split"],
                "video": str(video),
                "video_sha256": event["video_sha256"],
                "fps": fps,
                "release_time_in_clip_s": event["release_time_in_clip_s"],
                "release_frame_index": release_frame,
                "ball_observability_at_event_review": event["ball_observability"],
                "frames": event_rows,
            }
        )

    if len(review_rows) != 105:
        raise AssertionError(len(review_rows))
    draft = args.output / "gt_draft.json"
    draft.write_text(json.dumps(review_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "P_EYE_BATCH29_RELEASE_IDENTITY_GT_PILOT_V1",
        "status": "SELECTION_FROZEN_BEFORE_BALL_LOCATION_ANNOTATION",
        "scope": "new Batch29 train/development pilot; not sealed test",
        "release_labels": str(args.release_labels),
        "release_labels_sha256": sha256(args.release_labels),
        "selection": {
            "train": "one in-clip-release shot per each of 13 train source groups; PARTIAL preferred, then review order",
            "development": "first four in-clip-release shots per each eligible development source group",
            "development_limitation": "one development source had no visible release in the reviewed clips and is absent",
            "frame_offsets_from_human_release": list(OFFSETS),
            "model_prediction_used_for_ball_location_selection": False,
        },
        "counts": {
            "events": len(selected),
            "frames": len(review_rows),
            "train_events": sum(row["split"] == "train" for row in selected),
            "development_events": sum(row["split"] == "development" for row in selected),
            "train_sources": len({row["source_group"] for row in selected if row["split"] == "train"}),
            "development_sources": len({row["source_group"] for row in selected if row["split"] == "development"}),
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "events": event_manifest,
    }
    (args.output / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "review.html").write_text(
        review_page(
            review_rows,
            title="Batch29 Release Identity GT Pilot V1",
            storage_key="p-eye-batch29-release-identity-gt-pilot-v1",
            export_name="batch29_release_identity_gt",
        ),
        encoding="utf-8",
    )
    (args.output / "README_ZH.md").write_text(
        "# Batch29 release identity GT pilot\n\n"
        "共 21 次投篮、105 帧。先看右侧九帧时序，再判断左侧 TARGET 帧。\n\n"
        "- 能定位篮球：点 YES，再拖框。部分被手遮挡时，框可见轮廓并勾 Occluded。\n"
        "- 肉眼确认球不可见：点 NO。\n"
        "- 时序知道球存在但肉眼无法定位：点 AMBIGUOUS，并勾 Temporally inferred present；不要猜框。\n"
        "- 不显示任何模型候选或预测位置。\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
