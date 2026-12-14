"""Offline replay of a nine-frame detector gap; never changes product selection."""

import inspect
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import main as product
from backend.measurement import BallObservationCandidate, DenseBallFrameObservation


USER_REPORT = Path(r"local/data/temp/basketball-shot-ai/user007_accurate.json")
CONTROL_FILES = [
    ROOT / "artifacts/product_ball_candidates_clean25_20260921.json",
    ROOT / "artifacts/product_ball_candidates_cross_source_20260921.json",
]
OUTPUT = ROOT / "artifacts/product_ball_track_gap_007_ablation_20260921.json"


def previous_selector_source():
    source = inspect.getsource(product.select_dense_ball_track)
    marker = "# A short held-ball prefix can hide a longer flight track near release.\n    if not general_only and len(selected) < 4:"
    if source.count(marker) != 1:
        raise RuntimeError("Product alternative-seed gate changed; review this replay")
    return source.replace(marker, marker.replace("len(selected) < 4", "len(selected) < 3"))


def previous_selector():
    namespace = vars(product).copy()
    exec(previous_selector_source(), namespace)
    return namespace["select_dense_ball_track"]


def variant(max_gap):
    source = previous_selector_source()
    marker = "if frame_gap > 8:"
    if source.count(marker) != 1:
        raise RuntimeError("Product gap gate changed; review this replay")
    namespace = vars(product).copy()
    exec(source.replace(marker, f"if frame_gap > {max_gap}:"), namespace)
    return namespace["select_dense_ball_track"]


def short_track_variant():
    return product.select_dense_ball_track


def candidate(row):
    return BallObservationCandidate(
        bbox=row["bbox"],
        center_x_px=row.get("center_x_px", row.get("center", [None])[0]),
        center_y_px=row.get("center_y_px", row.get("center", [None, None])[1]),
        confidence=row["confidence"], source=row["source"],
    )


def frames_from_user(report):
    return [DenseBallFrameObservation(
        frame_index=row["frame_index"], timestamp=row["timestamp"],
        timestamp_source=row.get("timestamp_source"), image_data_url=None,
        general_ball_candidates=[candidate(item) for item in row.get("general_ball_candidates") or []],
        release_ball_candidates=[candidate(item) for item in row.get("release_ball_candidates") or []],
    ) for row in report["dense_ball_observations"]["frames"]]


def frames_from_snapshot(case):
    rows = {row["frame"]: row for row in case["frames"]}
    fps = case.get("fps", 30)
    return [DenseBallFrameObservation(
        frame_index=index, timestamp=index / fps,
        timestamp_source="fps_fallback", image_data_url=None,
        general_ball_candidates=[candidate(item) for item in rows.get(index, {}).get("general", [])],
        release_ball_candidates=[candidate(item) for item in rows.get(index, {}).get("specialist", [])],
    ) for index in range(case.get("scanned_frames", 112))]


def selected(frames):
    return [row.frame_index for row in frames if row.selected_ball_observation]


def compare(name, frames, release, width, height, previous, widened, short_track):
    old = selected(previous(frames, release, width, height))
    new = selected(widened(frames, release, width, height))
    alternative = selected(short_track(frames, release, width, height))
    return {"case": name, "release": release, "baseline": old, "gap10": new, "retry_if_under4": alternative}


def main():
    widened = variant(10)
    previous = previous_selector()
    short_track = short_track_variant()
    report = json.loads(USER_REPORT.read_text(encoding="utf-8"))
    meta = report["metadata"]
    rows = [compare("USER_007_accurate", frames_from_user(report), report["action_sequence"]["release_frame"],
                    meta["width"], meta["height"], previous, widened, short_track)]
    for path in CONTROL_FILES:
        for name, case in json.loads(path.read_text(encoding="utf-8")).items():
            rows.append(compare(name, frames_from_snapshot(case), case["release_candidate_frame"],
                                case.get("width", 852), case.get("height", 480), previous, widened, short_track))
    result = {"rules": ["candidate frame gap 8 -> 10", "retry alternative specialist seeds when base track has 3 points"], "cases": rows}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        if row["baseline"] != row["gap10"]:
            print(row["case"], len(row["baseline"]), len(row["gap10"]), row["gap10"])
    print("changed", sum(row["baseline"] != row["gap10"] for row in rows), "of", len(rows))
    for row in rows:
        if row["baseline"] != row["retry_if_under4"]:
            print("retry", row["case"], len(row["baseline"]), len(row["retry_if_under4"]), row["retry_if_under4"])
    print("retry changed", sum(row["baseline"] != row["retry_if_under4"] for row in rows), "of", len(rows))


if __name__ == "__main__":
    main()
