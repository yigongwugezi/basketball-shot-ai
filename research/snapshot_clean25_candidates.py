"""Capture current product candidates for burned CLEAN25 failure analysis."""

import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.main import build_dense_ball_observations, video_metadata  # noqa: E402


MANIFEST = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/FROZEN_CLEAN25.json")
PRODUCT_SUMMARY = ROOT / "artifacts" / "product_ball_track_clean25_20260921.json"
TARGETS = {"CLEAN25_PROVISIONAL_06", "CLEAN25_PROVISIONAL_07", "CLEAN25_PROVISIONAL_09"}


def candidate(item):
    return {
        "center": [round(item.center_x_px, 3), round(item.center_y_px, 3)],
        "bbox": [round(x, 3) for x in item.bbox],
        "confidence": round(item.confidence, 5),
        "source": item.source,
    }


def snapshot():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    releases = {
        item["case"]: item["release_candidate_frame"]
        for item in json.loads(PRODUCT_SUMMARY.read_text(encoding="utf-8"))["cases"]
    }
    output = {}
    for case in manifest["cases"]:
        name = case["clean_case_id"]
        if name not in TARGETS:
            continue
        video = Path(case["candidate_clip_path"])
        digest = hashlib.sha256(video.read_bytes()).hexdigest()
        if digest != case["candidate_clip_sha256"]:
            raise ValueError(f"Source video changed: {name}")
        evidence = build_dense_ball_observations(
            video, video_metadata(video),
            [{"key": "release", "frame_index": releases[name]}],
        )
        output[name] = {
            "source_id": case["source_id"],
            "clip_sha256": digest,
            "release_candidate_frame": releases[name],
            "scan_stride": evidence.scan_stride,
            "warnings": evidence.warnings,
            "frames": [
                {
                    "frame": frame.frame_index,
                    "general": [candidate(x) for x in frame.general_ball_candidates],
                    "specialist": [candidate(x) for x in frame.release_ball_candidates],
                    "selected": candidate(frame.selected_ball_observation)
                    if frame.selected_ball_observation else None,
                }
                for frame in evidence.frames
                if frame.general_ball_candidates or frame.release_ball_candidates
                or frame.selected_ball_observation
            ],
        }
        print(name, len(output[name]["frames"]), flush=True)
    return output


if __name__ == "__main__":
    assert len(TARGETS) == 3
    result = snapshot()
    (ROOT / "research" / "clean25_failure_candidate_snapshot_2026-09-21.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
