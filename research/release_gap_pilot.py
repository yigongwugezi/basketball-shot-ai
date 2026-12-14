"""Replay local release timing with a contiguous block of observations removed.

Run from the repository root with python -m research.release_gap_pilot.
Masking happens after the upstream event, wrist and identity have been selected.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.evaluate_p_eye_v5_event_local_release import decode, wrist_distance


DEFAULT_ROOT = Path("local/data/benchmarks/P-EYE-01")
FRESH = Path("FRESH_EXAM_V3_SOURCE_01")
CROSS = Path("V5_CROSS_SOURCE_REGRESSION")
OFFSETS = (-6, -3, 0)


def distance_samples(rows, side):
    samples = []
    for row in rows:
        distance = wrist_distance(row, side)
        if row["direct_ball_observation"] and distance is not None and math.isfinite(distance):
            samples.append((row["frame"], distance))
    return samples


def interpolate_crossing(samples):
    """First rising crossing of 1.5 diameters, linearly timed across a gap."""
    for (left, low), (right, high) in zip(samples, samples[1:]):
        if low < 1.5 <= high:
            return math.ceil(left + (1.5 - low) * (right - left) / (high - low))
    return None


def fit_separation(samples):
    """Fit wrist distance = offset + positive speed * max(0, frame - contact_end)."""
    if len(samples) < 4:
        return None
    time, distance = np.asarray(samples, dtype=float).T
    best_loss = math.inf
    prediction = None
    for contact_end in range(int(time[1]), int(time[-2])):
        elapsed = np.maximum(0.0, time - contact_end)
        design = np.column_stack((np.ones_like(elapsed), elapsed))
        offset, speed = np.linalg.lstsq(design, distance, rcond=None)[0]
        if speed <= 0:
            continue
        loss = np.sum((distance - offset - speed * elapsed) ** 2)
        if loss < best_loss:
            best_loss = loss
            prediction = contact_end + 1
    return prediction


def filled_rule_signals(visible, side, start, gap):
    """Give the frozen rule a linear estimate at each artificial missing frame."""
    if not gap:
        return visible
    supported = [r for r in visible if r["direct_ball_observation"] and wrist_distance(r, side) is not None]
    left = next((r for r in reversed(supported) if r["frame"] < start), None)
    right = next((r for r in supported if r["frame"] >= start + gap), None)
    if left is None or right is None:
        return visible
    filled = list(visible)
    for frame in range(start, start + gap):
        weight = (frame - left["frame"]) / (right["frame"] - left["frame"])

        def blend(a, b):
            return (1 - weight) * a + weight * b

        # Only this comparator lets the existing direct-support gate accept estimates.
        filled.append({"frame": frame, "direct_ball_observation": True, "interpolated": True,
                       "ball_xy": [blend(a, b) for a, b in zip(left["ball_xy"], right["ball_xy"])],
                       "ball_diameter_px": blend(left["ball_diameter_px"], right["ball_diameter_px"]),
                       "wrists": [{"side": side, "distance_diameters":
                                   blend(wrist_distance(left, side), wrist_distance(right, side))}]})
    return sorted(filled, key=lambda r: r["frame"])


def predictions(case, side, gap, offset):
    if not case["signals"]:
        return dict.fromkeys(("event_anchor", "frozen_rule", "filled_rule", "interpolation", "change_point"))
    event = case["event_frame"]
    start = event + offset
    visible = [row for row in case["signals"] if not start <= row["frame"] < start + gap]
    samples = distance_samples(visible, side)
    return {
        "event_anchor": event,
        "frozen_rule": decode({"event_frame": event, "signals": visible}, side)["release_frame"],
        "filled_rule": decode({"event_frame": event, "signals":
                               filled_rule_signals(visible, side, start, gap)}, side)["release_frame"],
        "interpolation": interpolate_crossing(samples),
        "change_point": fit_separation(samples),
    }


def summarize(rows):
    timed_cases = [row for row in rows if row["truth"] is not None]
    errors = [abs(row["prediction"] - row["truth"]) for row in timed_cases
              if row["prediction"] is not None]
    return {
        "labeled_trials": len(timed_cases), "predicted_trials": len(errors),
        "within_two": sum(error <= 2 for error in errors),
        "mae_if_predicted": round(mean(errors), 3) if errors else None,
        "unlabeled_or_ineligible_trials": len(rows) - len(timed_cases),
        "outputs_on_ineligible": sum(row["truth"] is None and row["prediction"] is not None for row in rows),
    }


def run(root, out):
    hashes = {}

    def read(relative):
        raw = (root / relative).read_bytes()
        hashes[str(relative)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    anchors = read(FRESH / "V4_INTERACTION_ANCHOR/INTERACTION_ANCHORS_V2_DUAL_WRIST.json")
    assert anchors["ground_truth_read"] is False
    anchors = {row["case"]: row for row in anchors["cases"]}
    all_rows = []
    summaries = []
    for group, key, folder, label_file, reference_file in (
        ("single_source", "case", FRESH / "V5_EVENT_LOCAL_RELEASE",
         FRESH / "FRESH_V3_RELEASE_GT_V1.json", "P_EYE_V5_EVENT_LOCAL_RELEASE_ABLATION_V1.json"),
        ("three_old_clips", "benchmark", CROSS, CROSS / "CROSS_SOURCE_RELEASE_GT_V1.json",
         "P_EYE_V5_CROSS_SOURCE_RELEASE_ABLATION_V1.json"),
    ):
        signals = read(folder / "RELEASE_SIGNALS_V1.json")
        assert signals["ground_truth_read"] is False
        group_rows = []
        for case in signals["cases"]:
            identifier = case[key]
            side = case.get("shooting_wrist_side")
            if key == "case" and case["signals"]:
                evidence = anchors[identifier]["evidence"]
                path = evidence.get("path") or []
                side = evidence.get("anchor_wrist_side") or (path[-1].get("wrist_side") if path else None)
                if not side:
                    saved = read(FRESH / "PREDICTIONS" / f"CASE_{identifier:02d}"
                                 / "A2_BASELINE/FIRST_PASS_X2_X2_2.json")
                    side = saved["human_ball_release"]["release_search"]["selected_side"]
            if case["signals"] and side not in {"left", "right"}:
                raise ValueError(f"Missing wrist anchor for {identifier}")
            for gap in (0, 3, 5):
                for offset in OFFSETS if gap else (0,):
                    for method, frame in predictions(case, side, gap, offset).items():
                        group_rows.append(dict(group=group, clip=identifier, gap=gap,
                                               offset=offset, event=case.get("event_frame"),
                                               method=method, prediction=frame))

        labels = {row[key]: row["release_frame"] for row in read(label_file)["cases"]}
        baseline = {row[key]: row["release_frame"] for row in read(folder / reference_file)["cases"]}
        if set(labels) != set(baseline) or set(labels) != {row["clip"] for row in group_rows}:
            raise ValueError(f"Clip identifiers differ in {group}")
        for row in group_rows:
            row["truth"] = labels[row["clip"]]
            if row["gap"] == 0 and row["method"] == "frozen_rule":
                if row["prediction"] != baseline[row["clip"]]:
                    raise ValueError(f"Frozen rule replay differs on {row['clip']}")
        all_rows.extend(group_rows)
        for gap, method in sorted({(row["gap"], row["method"]) for row in group_rows}):
            selected = [row for row in group_rows if row["gap"] == gap and row["method"] == method]
            hidden = [row for row in selected if row["truth"] is not None and row["event"] is not None
                      and 0 <= row["truth"] - row["event"] - row["offset"] < gap]
            summaries.append(dict(group=group, gap=gap, method=method, **summarize(selected),
                                  reference_frame_in_gap=summarize(hidden)))

    out.mkdir(parents=True, exist_ok=True)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    report = {"unit": "clip and mask placement; placements repeat each clip",
              "offsets_from_cached_event": OFFSETS, "input_sha256": hashes, "metrics": summaries}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("release_gap_pilot_20261208"))
    args = parser.parse_args()
    run(args.root, args.output)
