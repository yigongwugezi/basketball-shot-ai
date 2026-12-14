"""Measure product ball-track coverage on frozen clips; no ball-box accuracy claim."""

import argparse
import json
import time
from pathlib import Path

from backend.main import build_dense_ball_observations, video_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-manifest", type=Path, required=True)
    parser.add_argument("--release-candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cases = json.loads(args.case_manifest.read_text(encoding="utf-8"))["cases"]
    releases = {
        item["case"]: item["selected_frame"]
        for item in json.loads(args.release_candidates.read_text(encoding="utf-8"))["cases"]
    }
    rows = []
    for case in cases:
        name = case["clean_case_id"]
        video = Path(case["candidate_clip_path"])
        start = time.perf_counter()
        evidence = build_dense_ball_observations(
            video, video_metadata(video),
            [{"key": "release", "frame_index": releases[name]}],
        )
        selected = [
            frame.selected_ball_observation
            for frame in evidence.frames
            if frame.selected_ball_observation is not None
        ]
        row = {
            "case": name,
            "source": case["source_id"],
            "release_candidate_frame": releases[name],
            "scanned_frames": evidence.scanned_frame_count,
            "specialist_candidate_frames": evidence.release_ball_detected_frame_count,
            "general_candidate_frames": evidence.general_ball_detected_frame_count,
            "selected_direct_frames": len(selected),
            "selected_high_resolution_confirmed_frames": sum(
                "release_ball_yolo_hi_res" in item.source for item in selected
            ),
            "selected_general_only_frames": sum(item.source == "coco" for item in selected),
            "estimated_display_frames": sum(
                frame.display_ball_estimate is not None for frame in evidence.frames
            ),
            "warnings": evidence.warnings,
            "runtime_seconds": round(time.perf_counter() - start, 2),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = {
        "case_count": len(rows),
        "cases_with_selected_ball": sum(row["selected_direct_frames"] > 0 for row in rows),
        "cases_with_high_resolution_confirmation": sum(
            row["selected_high_resolution_confirmed_frames"] > 0 for row in rows
        ),
        "total_selected_direct_frames": sum(row["selected_direct_frames"] for row in rows),
        "total_high_resolution_confirmed_frames": sum(
            row["selected_high_resolution_confirmed_frames"] for row in rows
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
