"""Burned-data selector counterfactual; production code remains untouched."""

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.main import select_dense_ball_track  # noqa: E402
from backend.measurement import BallObservationCandidate, DenseBallFrameObservation  # noqa: E402


SNAPSHOT = ROOT / "research" / "clean25_failure_candidate_snapshot_2026-09-21.json"


def make_candidate(item):
    return BallObservationCandidate(
        bbox=item["bbox"], center_x_px=item["center"][0],
        center_y_px=item["center"][1], confidence=item["confidence"], source=item["source"],
    )


def replay(remove_false_f45):
    data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["CLEAN25_PROVISIONAL_09"]
    frames = []
    for row in data["frames"]:
        specialists = row["specialist"]
        if remove_false_f45 and row["frame"] == 45:
            specialists = []  # Oracle removal based on raw RGB; never a deployable detector.
        frames.append(DenseBallFrameObservation(
            frame_index=row["frame"], timestamp=row["frame"] / 30,
            timestamp_source="fps_fallback", image_data_url=None,
            general_ball_candidates=[make_candidate(x) for x in row["general"]],
            release_ball_candidates=[make_candidate(x) for x in specialists],
        ))
    selected = select_dense_ball_track(frames, data["release_candidate_frame"], 852, 480)
    return [
        {"frame": row.frame_index, "center": [row.selected_ball_observation.center_x_px,
                                               row.selected_ball_observation.center_y_px],
         "source": row.selected_ball_observation.source}
        for row in selected if row.selected_ball_observation
    ]


if __name__ == "__main__":
    baseline = replay(False)
    if [row["frame"] for row in baseline] != [45]:
        raise AssertionError(f"Snapshot did not reproduce product seed: {baseline}")
    print(json.dumps({"baseline": baseline, "oracle_remove_false_f45": replay(True)}, indent=2))
