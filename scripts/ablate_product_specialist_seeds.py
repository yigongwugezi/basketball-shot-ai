"""Replay product selection from frozen candidate boxes with alternate seed frames."""

import json
import math
import argparse
from pathlib import Path

from backend.main import select_dense_ball_track
from backend.measurement import BallObservationCandidate, DenseBallFrameObservation


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "artifacts" / "product_ball_candidates_clean25_20260921.json"
OUTPUT = ROOT / "artifacts" / "product_specialist_seed_ablation_clean25_20260921.json"


def candidate(row):
    return BallObservationCandidate(
        bbox=row["bbox"], center_x_px=row["center"][0],
        center_y_px=row["center"][1], confidence=row["confidence"], source=row["source"],
    )


def frames_for_case(case):
    rows = {row["frame"]: row for row in case["frames"]}
    fps = case.get("fps", 30)
    return [
        DenseBallFrameObservation(
            frame_index=index, timestamp=index / fps,
            timestamp_source="fps_fallback", image_data_url=None,
            general_ball_candidates=[candidate(item) for item in rows.get(index, {}).get("general", [])],
            release_ball_candidates=[candidate(item) for item in rows.get(index, {}).get("specialist", [])],
        )
        for index in range(case.get("scanned_frames", 112))
    ]


def selected_rows(frames):
    return [
        (frame.frame_index, frame.selected_ball_observation)
        for frame in frames if frame.selected_ball_observation is not None
    ]


def qualifies(track, release, max_release_gap):
    if len(track) < 3 or not any("release_ball_yolo" in item.source for _, item in track):
        return False
    if min(abs(frame - release) for frame, _ in track) > max_release_gap:
        return False
    first, last = track[0][1], track[-1][1]
    distance = math.hypot(last.center_x_px - first.center_x_px, last.center_y_px - first.center_y_px)
    return distance >= max(12, first.bbox[2] - first.bbox[0], first.bbox[3] - first.bbox[1])


def evaluate(case):
    frames = frames_for_case(case)
    release = case["release_candidate_frame"]
    width, height = case.get("width", 852), case.get("height", 480)
    max_release_gap = round(0.75 * case.get("fps", 30))
    baseline = selected_rows(select_dense_ball_track(frames, release, width, height))
    seed_frames = sorted({
        frame.frame_index for frame in frames
        if frame.release_ball_candidates and abs(frame.frame_index - release) <= max_release_gap
    })
    alternatives = []
    for seed in seed_frames:
        track = selected_rows(select_dense_ball_track(frames, seed, width, height))
        if qualifies(track, release, max_release_gap):
            alternatives.append((seed, track))
    best = max(
        alternatives,
        key=lambda row: (len(row[1]), -min(abs(frame - release) for frame, _ in row[1])),
        default=None,
    )
    proposal = best[1] if best and len(best[1]) > len(baseline) else baseline
    return {
        "release": release,
        "baseline": [frame for frame, _ in baseline],
        "best_seed": best[0] if best else None,
        "best": [frame for frame, _ in best[1]] if best else [],
        "proposal": [frame for frame, _ in proposal],
        "qualifying_alternatives": len(alternatives),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cases = json.loads(args.snapshot.read_text(encoding="utf-8"))
    results = {name: evaluate(case) for name, case in cases.items()}
    if "CLEAN25_PROVISIONAL_09" in results:
        assert results["CLEAN25_PROVISIONAL_09"]["baseline"] in ([45], [47, 50, 51, 52])
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, result in results.items():
        if result["baseline"] != result["proposal"]:
            print(name, len(result["baseline"]), len(result["proposal"]), result["best_seed"])


if __name__ == "__main__":
    main()
