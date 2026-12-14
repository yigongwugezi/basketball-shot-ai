"""Create a compact, location-blind raw-frame GT pack from burned V7 clips."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ablate_wasb_identity_gaps import load, save, sha256, direct, EXPANSION
from scripts.prepare_p_eye_01_canonical import review_page

SOURCE = Path(r"local/data/experiments/EYE_EVENT_IDENTITY_V1/WASB_IDENTITY_GAP_ABLATION_V2")


def eligible(identity, release):
    epoch = release.get("release_epoch", {})
    frames = set(release.get("trusted_flight", {}).get("frames", []))
    lower, upper = epoch.get("lower_frame"), epoch.get("upper_frame")
    if lower is not None and upper is not None:
        frames.update(range(int(lower), int(upper) + 1))
    return sorted((
        row for row in identity.get("track", [])
        if int(row["frame_index"]) in frames and direct(row) and not row.get("is_strong_anchor")
        and float(row.get("raw_confidence") or 0) < .15
    ), key=lambda row: int(row["frame_index"]))


def representatives(rows):
    runs = []
    for row in rows:
        if not runs or int(row["frame_index"]) > int(runs[-1][-1]["frame_index"]) + 1:
            runs.append([row])
        else:
            runs[-1].append(row)
    return [min(run, key=lambda row: (float(row.get("raw_confidence") or 0), int(row["frame_index"]))) for run in runs]


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    frames_out, contexts_out = output / "frames", output / "contexts"
    frames_out.mkdir(); contexts_out.mkdir()
    plan = load(SOURCE / "PLAN.json")
    v7 = {row["case"]: row for row in load(EXPANSION / "P_EYE_V7_CONSERVATIVE_ARBITRATION_BURNED_EVIDENCE_V3.json")["cases"]}
    rows, sealed, cases = [], [], []
    for entry in plan["cases"]:
        if entry["scope"] != "V7":
            continue
        name = entry["case"]
        identity = load(SOURCE / "ordinary_ft" / name / "IDENTITY.json")
        release = load(SOURCE / "ordinary_ft" / name / "RELEASE.json")
        selected = representatives(eligible(identity, release))
        if not selected:
            continue
        manifest = load(Path(entry["directory"]) / "canonical_manifest.json")
        case_rows = []
        for observation in selected:
            frame = int(observation["frame_index"])
            key = f"{name}__f{frame:06d}"
            source = Path(entry["directory"]) / "frames" / f"frame_{frame:06d}.jpg"
            destination = frames_out / f"{key}.jpg"
            shutil.copy2(source, destination)
            context_images = []
            for nearby in range(frame - 2, frame + 3):
                image = cv2.imread(str(Path(entry["directory"]) / "frames" / f"frame_{nearby:06d}.jpg"))
                if image is None:
                    raise FileNotFoundError((name, nearby))
                height = 180
                image = cv2.resize(image, (round(image.shape[1] * height / image.shape[0]), height))
                cv2.putText(image, f"f{nearby}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
                context_images.append(image)
            context_path = contexts_out / f"{key}.jpg"
            if not cv2.imwrite(str(context_path), cv2.hconcat(context_images), [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(context_path)
            row = {
                "annotation_id": key, "case": name, "source_group": v7[name]["source"],
                "frame_index": frame, "timestamp_s": frame / float(manifest["fps"]),
                "image": f"frames/{destination.name}", "context_image": f"contexts/{context_path.name}",
                "review_status": "TODO", "ball_visible": None, "gt_bbox_xyxy": None,
                "gt_center_xy": None, "gt_apparent_diameter_px": None, "occluded": None,
                "ambiguous": None, "temporally_inferred_present": None,
                "near_hand": None, "free_flight": None, "near_rim": None,
                "notes": "", "preannotation_non_gt": {"status": "SEALED_NOT_SHOWN", "detections": []},
            }
            rows.append(row); case_rows.append(frame)
            sealed.append({"annotation_id": key, "selected_observation": observation})
        cases.append({"case": name, "source_group": v7[name]["source"], "frames": case_rows})
    save(output / "gt_draft.json", rows)
    save(output / "SEALED_PREDICTIONS_DO_NOT_OPEN_WHILE_LABELING.json", sealed)
    sealed_hash = sha256(output / "SEALED_PREDICTIONS_DO_NOT_OPEN_WHILE_LABELING.json")
    manifest = {
        "schema_version": "P_EYE_WEAK_OBSERVATION_GT_PACK_V1", "scope": "burned V7 development only",
        "selection": "minimum raw confidence in every contiguous run of non-strong direct observations below frozen A2 0.15, restricted to frozen ReleaseEpoch union TrustedFlight",
        "selection_is_model_informed": True, "annotation_view_shows_prediction_location": False,
        "context": "raw RGB target plus +/-2 raw frames; no boxes or point overlays",
        "source_artifact": str(SOURCE), "source_plan_sha256": sha256(SOURCE / "PLAN.json"),
        "sealed_predictions_sha256": sealed_hash, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cases": cases, "frames": len(rows), "source_groups": len({row["source_group"] for row in cases}),
        "status": "AWAITING_BLIND_HUMAN_GT",
    }
    save(output / "MANIFEST.json", manifest)
    (output / "review.html").write_text(review_page(rows, title="P-EYE Weak Observation GT Pack V2",
                                                   storage_key="p-eye-weak-observation-gt-pack-v1",
                                                   export_name="weak_observation_gt"), encoding="utf-8")
    (output / "README.txt").write_text(
        "请打开 review.html。每帧先看右侧原始前后帧，再判断篮球是否可见。\n"
        "可见：点 YES 后在左侧目标帧拖出篮球框；不可见点 NO；无法确定点 AMBIGUOUS。\n"
        "如果肉眼无法定位、但前后时序表明球仍在：点 AMBIGUOUS，再勾选 Temporally inferred present；不要猜框，也不要点 NO。\n"
        "不要打开 SEALED_PREDICTIONS_DO_NOT_OPEN_WHILE_LABELING.json。完成后点击 Export verified GT。\n"
        "这是 burned development 标注，不是 fresh exam。\n", encoding="utf-8")
    print(json.dumps({"frames": len(rows), "cases": len(cases), "sources": manifest["source_groups"],
                      "output": str(output), "sealed_sha256": sealed_hash}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
