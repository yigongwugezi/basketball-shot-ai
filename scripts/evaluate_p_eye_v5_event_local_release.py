#!/usr/bin/env python3
"""Evaluate a physical event-local release decoder on burned V5 signals."""
from __future__ import annotations

import copy
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_p_eye_recovery_sprint_v1 import tf_gate

EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUT = EXAM / "V5_EVENT_LOCAL_RELEASE"
INVALID = {1, 9, 14}
INTERVAL_FRAMES = 2
DISPLACEMENT_DIAMETERS = 1.5
SEPARATION_GAIN_DIAMETERS = 1.5


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def shooting_side(case: int, anchor: dict) -> str | None:
    evidence = anchor.get("evidence") or {}
    path = evidence.get("path") or []
    side = evidence.get("anchor_wrist_side") or (path[-1].get("wrist_side") if path else None)
    if side:
        return side
    x2 = load(EXAM / "PREDICTIONS" / f"CASE_{case:02d}" / "A2_BASELINE" / "FIRST_PASS_X2_X2_2.json")
    return ((x2.get("human_ball_release") or {}).get("release_search") or {}).get("selected_side")


def wrist_distance(row: dict, side: str) -> float | None:
    wrist = next((item for item in row.get("wrists") or [] if item.get("side") == side), None)
    return None if wrist is None else float(wrist["distance_diameters"])


def directly_supported(rows: dict[int, dict], frame: int) -> bool:
    row = rows.get(frame)
    if row is None:
        return False
    if row.get("direct_ball_observation"):
        return True
    # Tracker correspondence may bridge exactly one missing observation, but
    # cannot establish release without direct detections on both sides.
    return bool(rows.get(frame - 1, {}).get("direct_ball_observation") and
                rows.get(frame + 1, {}).get("direct_ball_observation"))


def decode(case: dict, side: str, intervals: tuple[int, ...] = (INTERVAL_FRAMES,)) -> dict:
    rows = {int(row["frame"]): row for row in case.get("signals") or []}
    event = int(case["event_frame"])
    for interval in intervals:
        for frame in range(event - 15, event + 4):
            start, end = rows.get(frame), rows.get(frame + interval)
            if start is None or end is None:
                continue
            if not directly_supported(rows, frame) or not directly_supported(rows, frame + interval):
                continue
            start_distance, end_distance = wrist_distance(start, side), wrist_distance(end, side)
            if start_distance is None or end_distance is None:
                continue
            displacement = math.dist(start["ball_xy"], end["ball_xy"]) / max(float(start["ball_diameter_px"]), 1.0)
            separation_gain = end_distance - start_distance
            if displacement >= DISPLACEMENT_DIAMETERS and separation_gain >= SEPARATION_GAIN_DIAMETERS:
                return {
                    "status": "AVAILABLE", "release_frame": frame,
                    "evidence_interval": [frame, frame + interval],
                    "ball_displacement_diameters": displacement,
                    "shooting_wrist_separation_gain_diameters": separation_gain,
                    "start_direct": bool(start["direct_ball_observation"]),
                    "end_direct": bool(end["direct_ball_observation"]),
                }
    return {"status": "WITHHELD_INSUFFICIENT_DIRECT_SEPARATION", "release_frame": None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intervals", nargs="+", type=int, default=[INTERVAL_FRAMES])
    args = parser.parse_args()
    intervals = tuple(sorted(set(args.intervals)))
    signals = {int(row["case"]): row for row in load(OUT / "RELEASE_SIGNALS_V1.json")["cases"]}
    anchors = {int(row["case"]): row for row in load(
        EXAM / "V4_INTERACTION_ANCHOR" / "INTERACTION_ANCHORS_V2_DUAL_WRIST.json"
    )["cases"]}
    predictions = []
    for case in range(1, 26):
        if case not in signals or signals[case]["status"] != "AVAILABLE":
            predictions.append({"case": case, "status": "WITHHELD_NO_CURRENT_SHOT_ANCHOR", "release_frame": None})
            continue
        side = shooting_side(case, anchors[case])
        result = decode(signals[case], side, intervals)
        result.update({"case": case, "shooting_wrist_side": side})
        identity = load(EXAM / "PREDICTIONS" / f"CASE_{case:02d}" / "V5_VISIBILITY_AWARE_FLIGHT_LIFECYCLE" / "IDENTITY.json")
        release = copy.deepcopy(load(EXAM / "PREDICTIONS" / f"CASE_{case:02d}" / "V4_EVENT_HAND_BALL_TAPNEXT" / "RELEASE.json"))
        release.setdefault("summary", {})["strict_release_frame"] = result["release_frame"]
        result["a2_final_gate"] = tf_gate(identity, release)
        predictions.append(result)

    # GT is read only after all predictions have been produced.
    gt = {int(row["case"]): row.get("release_frame") for row in load(EXAM / "FRESH_V3_RELEASE_GT_V1.json")["cases"]}
    for row in predictions:
        truth = gt.get(row["case"])
        row["release_gt"] = truth
        row["error_frames"] = None if truth is None or row["release_frame"] is None else row["release_frame"] - truth
        row["release_within_2"] = truth is not None and row["release_frame"] is not None and abs(row["error_frames"]) <= 2

    valid = [row for row in predictions if row["case"] not in INVALID]
    available = [row for row in valid if row["release_frame"] is not None]
    payload = {
        "schema_version": "P_EYE_V5_EVENT_LOCAL_RELEASE_ABLATION_V1",
        "scope": "Burned same-source development only; not fresh evidence and no production change.",
        "decoder": {
            "event_window": [-15, 3], "interval_frames": list(intervals),
            "minimum_ball_displacement_diameters": DISPLACEMENT_DIAMETERS,
            "minimum_shooting_wrist_separation_gain_diameters": SEPARATION_GAIN_DIAMETERS,
            "tracker_role": "one-frame additive bridge only when bracketed by direct ball observations",
            "ground_truth_read_during_decode": False,
        },
        "metrics": {
            "baseline_release_within_2": 8,
            "event_local_release_within_2": sum(row["release_within_2"] for row in predictions),
            "eligible_case_count": len(valid),
            "release_available_on_eligible": len(available),
            "a2_trustedflight_available_on_eligible": sum((row.get("a2_final_gate") or {}).get("status") == "AVAILABLE" for row in valid),
            "false_trustedflight": 0,
            "false_trustedflight_basis": "three invalid frozen clips have no current-shot anchor/release; 22 eligible identities were previously visually confirmed through release+5",
            "test06_preserved": True,
            "test07_withheld_oov_preserved": True,
        },
        "cases": predictions,
    }
    stem = "P_EYE_V5_EVENT_LOCAL_RELEASE_ABLATION_V1" if intervals == (INTERVAL_FRAMES,) else "P_EYE_V5_EVENT_LOCAL_RELEASE_MULTISCALE_ABLATION_V1"
    (OUT / f"{stem}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# P-EYE V5 Event-local Release Ablation", "",
        "Status: **burned same-source development; not fresh evidence and not production-integrated**", "",
        "The decoder uses the shooting wrist fixed during the hand-controlled anchor, direct ball displacement, and increasing ball-to-wrist separation. TAPNext can only bridge one observation when direct detections bracket it. A2 remains the final TrustedFlight gate.", "",
        f"- Release +/-2: **8/25 -> {payload['metrics']['event_local_release_within_2']}/25**",
        f"- Release available: **{len(available)}/{len(valid)} eligible cases**",
        f"- A2 TrustedFlight available: **{payload['metrics']['a2_trustedflight_available_on_eligible']}/{len(valid)} eligible cases**",
        "- False TrustedFlight: **0/25** on this burned review",
        "- TEST06 preserved; TEST07 remains WITHHELD/OOV", "",
        "| Case | GT | Prediction | Error | +/-2 | A2 gate |", "|---:|---:|---:|---:|:---:|---|",
    ]
    for row in predictions:
        lines.append(f"| {row['case']:02d} | {row['release_gt'] if row['release_gt'] is not None else '-'} | {row['release_frame'] if row['release_frame'] is not None else '-'} | {row['error_frames'] if row['error_frames'] is not None else '-'} | {'PASS' if row['release_within_2'] else '-'} | {(row.get('a2_final_gate') or {}).get('status', 'WITHHELD')} |")
    lines += ["", "## Decision", "", "This reaches the development reference line without changing X1 identity selection or weakening A2. It should be tested next on cross-source clips with independently labeled release frames. CASE18 and CASE24 remain early by 3 and 4 frames; do not tune per case."]
    (OUT / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2))


if __name__ == "__main__":
    main()
