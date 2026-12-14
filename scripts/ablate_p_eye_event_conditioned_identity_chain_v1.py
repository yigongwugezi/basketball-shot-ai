#!/usr/bin/env python3
"""Burned-only first ablation for an event-conditioned physical identity chain."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    PreReleaseRescueConfig,
    _candidate_local_score,
    _candidate_track_item,
    frozen_release_for_identity,
    static_locus_risk,
    wrist_track_from_x2,
)
from backend.p_eye_state_aware_fusion import Candidate
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
from scripts.run_p_eye_recovery_v2_tapnext_ablation import automatic_anchor
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import (
    MATCH_RADIUS_DIAMETERS,
    ambiguous_point,
    full_pool,
    recoverable_visibility_blink,
)

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
V2 = DATA / "P_EYE_RECOVERY_V2"
V3 = DATA / "P_EYE_RECOVERY_V3"
OUT = DATA / "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_V1"
FAILURES = {5, 7, 8, 11, 13, 14, 15, 16}
FALSE_TF = {5, 7, 8}
VARIANTS = ("EVENT_DP", "EVENT_DP_STATIC_CONFLICT")
EXPERIMENT_SCHEMA = "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_CHAIN_V1"
REPORT_TITLE = "P-EYE Event-Conditioned Physical Identity Chain V1"
SEARCH_ALGORITHM = "beam_search_width_96"
PROPAGATE_CORRESPONDENCE = False
BIDIRECTIONAL_DIRECT_GAP_FILL = False


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(slots=True)
class ChainState:
    score: float
    selected: dict[int, Candidate]
    last_two: tuple[Candidate, ...]
    ambiguous_frames: tuple[int, ...]
    consecutive_gaps: int = 0


def predicted_xy(last_two: tuple[Candidate, ...], frame: int) -> tuple[float, float] | None:
    if len(last_two) < 2:
        return None
    a, b = last_two[-2:]
    dt = max(1, b.frame_index - a.frame_index)
    horizon = frame - b.frame_index
    return b.center_x + horizon * (b.center_x - a.center_x) / dt, b.center_y + horizon * (b.center_y - a.center_y) / dt


def size_score(previous: Candidate, candidate: Candidate) -> float:
    a = max(float(previous.short_side or 1.0), 1.0)
    b = max(float(candidate.short_side or 1.0), 1.0)
    return math.exp(-abs(math.log(b / a)) / 0.35)  # Frozen FusionConfig.size_log_scale.


def candidate_increment(
    candidate: Candidate,
    previous: Candidate,
    prediction: tuple[float, float] | None,
    tracker: dict | None,
    wrist: tuple[float, float] | None,
    pose_frame: int,
    config: PreReleaseRescueConfig,
) -> tuple[float, dict] | None:
    diameter = max(float(candidate.short_side or previous.short_side or 1.0), 1.0)
    tracker_distance = None
    if tracker and tracker.get("visible"):
        tracker_distance = math.hypot(candidate.center_x - tracker["xy"][0], candidate.center_y - tracker["xy"][1])
    motion_distance = None if prediction is None else math.hypot(candidate.center_x - prediction[0], candidate.center_y - prediction[1])
    radius = MATCH_RADIUS_DIAMETERS * diameter
    if (tracker_distance is None or tracker_distance > radius) and (motion_distance is None or motion_distance > radius):
        return None

    tracker_agreement = 0.0 if tracker_distance is None else math.exp(-tracker_distance / max(2.0 * diameter, 1.0))
    motion_agreement = 0.0 if motion_distance is None else math.exp(-motion_distance / max(2.0 * diameter, 1.0))
    temporal = max(tracker_agreement, motion_agreement)
    evidence, _ = _candidate_local_score(candidate, config)
    interaction = 0.0
    hand_distance = None
    if wrist is not None:
        hand_distance = math.hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1]) / diameter
        if candidate.frame_index <= pose_frame:
            interaction = math.exp(-hand_distance / config.hand_distance_scale_diameters)
    increment = (
        config.detector_weight * evidence
        + config.temporal_weight * temporal
        + config.size_weight * size_score(previous, candidate)
        + config.interaction_weight * interaction
    )
    return increment, {
        "candidate_id": candidate.observation_id,
        "phase": "HAND_CONTROLLED" if candidate.frame_index < pose_frame else ("RELEASE_TRANSITION" if candidate.frame_index == pose_frame else "FREE_FLIGHT"),
        "direct": True,
        "detector_evidence": round(evidence, 6),
        "tracker_agreement": round(tracker_agreement, 6),
        "motion_agreement": round(motion_agreement, 6),
        "hand_distance_diameters": round(hand_distance, 6) if hand_distance is not None else None,
        "increment": round(increment, 6),
    }


def forward_dp(
    pools: dict[int, list[Candidate]],
    anchor: tuple,
    trace: dict[int, dict],
    wrists: dict[int, tuple[float, float]],
    end: int,
    variant: str,
) -> tuple[ChainState, list[dict], float]:
    config = PreReleaseRescueConfig()
    anchor_frame, anchor_candidate, pose_frame, _ = anchor
    beam = [ChainState(0.0, {anchor_frame: anchor_candidate}, (anchor_candidate,), ())]
    frame_audit: list[dict] = []
    for frame in range(anchor_frame + 1, end + 1):
        tracker = trace.get(frame)
        if not (tracker and tracker.get("visible")) and not recoverable_visibility_blink(trace, frame):
            frame_audit.append({"frame": frame, "status": "VISIBILITY_TERMINATED"})
            break
        expanded: list[ChainState] = []
        frame_options = 0
        for state in beam:
            previous = state.last_two[-1]
            prediction = predicted_xy(state.last_two, frame)
            accepted = []
            for candidate in pools.get(frame) or []:
                scored = candidate_increment(candidate, previous, prediction, tracker, wrists.get(frame), int(pose_frame), config)
                if scored is not None:
                    accepted.append((scored[0], candidate, scored[1]))
            frame_options = max(frame_options, len(accepted))
            if accepted:
                for increment, candidate, _ in accepted:
                    selected = dict(state.selected)
                    selected[frame] = candidate
                    expanded.append(ChainState(
                        state.score + increment,
                        selected,
                        (*state.last_two, candidate)[-2:],
                        state.ambiguous_frames,
                        0,
                    ))
            elif state.consecutive_gaps < 2:  # Frozen FusionConfig.max_gap_frames.
                expanded.append(ChainState(
                    state.score - 0.20,  # Frozen FusionConfig.gap_penalty.
                    dict(state.selected),
                    state.last_two,
                    (*state.ambiguous_frames, frame),
                    state.consecutive_gaps + 1,
                ))
        if not expanded:
            frame_audit.append({"frame": frame, "status": "NO_REACHABLE_DIRECT_NODE"})
            break
        expanded.sort(key=lambda item: item.score, reverse=True)
        beam = expanded[: config.beam_width]
        frame_audit.append({"frame": frame, "status": "DP_ADVANCED", "reachable_options": frame_options, "beam": len(beam)})

    def final_score(state: ChainState) -> float:
        if variant.endswith("STATIC_CONFLICT"):
            risk = static_locus_risk(list(state.selected.values()), wrists, config)
            return state.score - config.interaction_weight * risk
        return state.score

    winner = max(beam, key=final_score)
    risk = static_locus_risk(list(winner.selected.values()), wrists, config)
    return winner, frame_audit, risk


def build_identity(x1: dict, x2: dict, pools: dict[int, list[Candidate]], anchor: tuple, trace: dict[int, dict], end: int, variant: str) -> tuple[dict, dict]:
    config = PreReleaseRescueConfig()
    _, wrists = wrist_track_from_x2(x2)
    anchor_frame, anchor_candidate, pose_frame, fps = anchor
    start = max(min(pools), int(pose_frame) - round(config.search_pre_seconds * float(fps)))
    preselected: dict[int, Candidate] = {}
    for frame in range(start, anchor_frame):
        wrist = wrists.get(frame)
        if wrist is None or not pools.get(frame):
            continue
        candidate = min(
            pools[frame],
            key=lambda item: math.hypot(item.center_x - wrist[0], item.center_y - wrist[1]) / max(item.short_side or 1.0, 1.0),
        )
        distance = math.hypot(candidate.center_x - wrist[0], candidate.center_y - wrist[1]) / max(candidate.short_side or 1.0, 1.0)
        if distance <= config.alternative_near_distance_diameters:
            preselected[frame] = candidate

    winner, audit, static_risk = forward_dp(pools, anchor, trace, wrists, end, variant)
    selected = {**preselected, **winner.selected}
    ambiguous_frames = list(winner.ambiguous_frames)
    filled_frames: list[dict] = []
    if BIDIRECTIONAL_DIRECT_GAP_FILL:
        for frame in list(ambiguous_frames):
            before = max((value for value in selected if value < frame), default=None)
            after = min((value for value in selected if value > frame), default=None)
            if before is None or after is None or after - before > 3:  # Frozen max_gap_frames + one edge.
                continue
            left, right = selected[before], selected[after]
            alpha = (frame - before) / (after - before)
            target = (
                left.center_x + alpha * (right.center_x - left.center_x),
                left.center_y + alpha * (right.center_y - left.center_y),
            )
            options = []
            for candidate in pools.get(frame) or []:
                diameter = max(float(candidate.short_side or left.short_side or right.short_side or 1.0), 1.0)
                distance = math.hypot(candidate.center_x - target[0], candidate.center_y - target[1])
                if distance > MATCH_RADIUS_DIAMETERS * diameter:
                    continue
                evidence, _ = _candidate_local_score(candidate, config)
                agreement = math.exp(-distance / max(2.0 * diameter, 1.0))
                options.append((config.detector_weight * evidence + config.temporal_weight * agreement, candidate, distance, agreement))
            if not options:
                continue
            _, candidate, distance, agreement = max(options, key=lambda item: item[0])
            selected[frame] = candidate
            ambiguous_frames.remove(frame)
            filled_frames.append({
                "frame": frame,
                "candidate_id": candidate.observation_id,
                "bracketing_direct_frames": [before, after],
                "distance_to_bracket_interpolation_px": round(distance, 6),
                "agreement": round(agreement, 6),
                "direct": True,
            })
    track = []
    last_two: tuple[Candidate, ...] = ()
    for frame in sorted(selected):
        candidate = selected[frame]
        item = _candidate_track_item(candidate)
        if PROPAGATE_CORRESPONDENCE and frame > anchor_frame and last_two:
            scored = candidate_increment(
                candidate,
                last_two[-1],
                predicted_xy(last_two, frame),
                trace.get(frame),
                wrists.get(frame),
                int(pose_frame),
                config,
            )
            if scored is not None:
                evidence = scored[1]
                agreement = max(float(evidence["tracker_agreement"]), float(evidence["motion_agreement"]))
                if item["observation_type"] == "OBSERVED_SINGLE_EYE":
                    item["observation_type"] = "OBSERVED_LOW_CONF_RESCUED"
                    item["local_fusion_score"] = round(
                        min(1.0, float(item["local_fusion_score"]) + config.temporal_weight * agreement), 6
                    )
                item["evidence"].append({
                    "source": "event_conditioned_identity_chain",
                    "role": "additive_correspondence_for_existing_direct_candidate",
                    "tracker_agreement": evidence["tracker_agreement"],
                    "motion_agreement": evidence["motion_agreement"],
                    "direct": False,
                })
        track.append(item)
        last_two = (*last_two, candidate)[-2:]
    for frame in ambiguous_frames:
        tracker = trace.get(frame)
        if tracker and tracker.get("visible"):
            track.append(ambiguous_point(frame, tracker, float(anchor_candidate.short_side or 1.0), float(fps)))
    track.sort(key=lambda item: int(item["frame_index"]))
    identity = copy.deepcopy(x1)
    identity["track"] = track
    identity["event_conditioned_physical_identity_chain_v1"] = {
        "variant": variant,
        "search_algorithm": SEARCH_ALGORITHM,
        "propagates_correspondence_provenance": PROPAGATE_CORRESPONDENCE,
        "bidirectional_direct_gap_fill": BIDIRECTIONAL_DIRECT_GAP_FILL,
        "bidirectional_filled_frames": filled_frames,
        "production_eligible": False,
        "uses_gt_for_inference": False,
        "anchor": {"frame": anchor_frame, "candidate_id": anchor_candidate.observation_id},
        "pose_event_frame": int(pose_frame),
        "direct_selected_frames": len(selected),
        "ambiguous_frames": ambiguous_frames,
        "path_score": round(winner.score, 6),
        "static_conflict_risk": round(static_risk, 6),
        "event_role": "conditions node/edge scores; never creates a basketball observation",
        "tracker_role": "additive correspondence only; tracker-only positions remain AMBIGUOUS",
        "frame_audit": audit,
    }
    return identity, identity["event_conditioned_physical_identity_chain_v1"]


def cached_trace(case: int, anchor_frame: int, end: int) -> dict[int, dict]:
    paths = sorted((V3 / "tapnext_gap_aware_traces").glob(f"CASE_{case:02d}_f{anchor_frame}_to_f*.json"))
    if not paths:
        raise FileNotFoundError(f"No frozen TAPNext trace for CASE{case:02d} anchor f{anchor_frame}")
    raw = load(paths[0])
    return {int(frame): value for frame, value in raw.items() if int(frame) <= end}


def infer() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    rows = []
    for case in range(1, 26):
        case_dir = FIRST / f"CASE_{case:02d}"
        x1 = load(case_dir / "FIRST_PASS_X1.json")
        x2 = load(case_dir / "FIRST_PASS_X2_X2_2.json")
        if case not in FAILURES:
            rows.append({"case": case, "role": "CONTROL", "status": "PRESERVED_FROZEN_A2"})
            continue
        pools = full_pool(x1)
        anchor = automatic_anchor(x1, x2, pools)
        if anchor is None:
            rows.append({"case": case, "role": "FAILURE", "status": "WITHHELD_NO_DIRECT_ANCHOR"})
            continue
        end = min(max(pools), int(anchor[2]) + round(PreReleaseRescueConfig().search_post_seconds * float(anchor[3])))
        trace = cached_trace(case, int(anchor[0]), end)
        variants = {}
        for variant in VARIANTS:
            identity, chain = build_identity(x1, x2, pools, anchor, trace, end, variant)
            release, attempt = frozen_release_for_identity(identity, x2)
            variants[variant] = {
                "selected": {str(item["frame_index"]): item.get("observation_id") for item in identity["track"]},
                "observation_types": {str(item["frame_index"]): item.get("observation_type") for item in identity["track"]},
                "strict_release_frame": (release.get("summary") or {}).get("strict_release_frame"),
                "valid_release_epoch": bool(attempt.get("valid_epoch")),
                "a2_gate": tf_gate(identity, release),
                "chain": chain,
            }
        rows.append({"case": case, "role": "FAILURE", "status": "INFERENCE_COMPLETE", "variants": variants})
    payload = {
        "schema_version": f"{EXPERIMENT_SCHEMA}_INFERENCE",
        "scope": "burned CLEAN25 inference; sealed before independent ball/release GT scoring",
        "git_head": "f0fce5f7404f0b469a665994cb44055fedd5729e",
        "uses_gt_for_inference": False,
        "variants": list(VARIANTS),
        "controls_policy": "preserve already-qualified frozen A2 controls",
        "cases": rows,
    }
    save(OUT / "SEALED_INFERENCE.json", payload)
    save(OUT / "INFERENCE_COMPLETE.json", {"sealed": True, "sha256": sha256(OUT / "SEALED_INFERENCE.json")})
    print(json.dumps({"sealed_cases": len(rows), "output": str(OUT)}, indent=2))


def score() -> None:
    sealed_path = OUT / "SEALED_INFERENCE.json"
    completion = load(OUT / "INFERENCE_COMPLETE.json")
    if sha256(sealed_path) != completion["sha256"]:
        raise RuntimeError("Sealed inference hash mismatch")
    if (OUT / "RESULTS.json").exists():
        raise FileExistsError("Refusing to overwrite scored results")
    sealed = load(sealed_path)
    post_gt = {int(row["case"]): row for row in load(V2 / "POST_RELEASE_BALL_GT_V1.json")["cases"]}
    human_release = {index + 1: row["human_release_reference_frame"] for index, row in enumerate(load(DATA / "HUMAN_RELEASE_GT_V1.json")["labels"])}
    v3 = load(V3 / "GAP_AWARE_TAPNEXT_ABLATION_V2.json")
    scored_cases = []
    aggregates = {}
    for variant in VARIANTS:
        repaired = release_hits = event_consistent = false_tf = available = 0
        per_case = []
        for row in sealed["cases"]:
            case = int(row["case"])
            if row["role"] == "CONTROL":
                x2 = load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X2_X2_2.json")
                strict = (x2.get("summary") or {}).get("strict_release_frame")
                release_hits += strict is not None and abs(int(strict) - int(human_release[case])) <= 2
                available += tf_gate(load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X1.json"), x2)["status"] == "AVAILABLE"
                continue
            if row["status"] != "INFERENCE_COMPLETE":
                per_case.append({"case": case, "identity_repaired": False, "release_within_2": False, "a2": "WITHHELD"})
                continue
            result = row["variants"][variant]
            labels = [item for item in post_gt[case]["frames"] if item.get("matched_candidate_id")]
            hits = sum(result["selected"].get(str(item["frame"])) == item["matched_candidate_id"] for item in labels)
            identity_ok = bool(labels) and hits == len(labels)
            release_ok = result["strict_release_frame"] is not None and abs(int(result["strict_release_frame"]) - int(human_release[case])) <= 2
            a2_available = result["a2_gate"]["status"] == "AVAILABLE"
            repaired += identity_ok
            release_hits += release_ok
            event_ok = identity_ok and release_ok
            event_consistent += event_ok
            available += a2_available
            false_tf += case in FALSE_TF and a2_available and not event_ok
            per_case.append({
                "case": case,
                "candidate_hits": hits,
                "candidate_denominator": len(labels),
                "identity_repaired": identity_ok,
                "event_consistent": event_ok,
                "strict_release_frame": result["strict_release_frame"],
                "release_within_2": release_ok,
                "a2": result["a2_gate"],
                "static_conflict_risk": result["chain"]["static_conflict_risk"],
                "ambiguous_frames": result["chain"]["ambiguous_frames"],
            })
        aggregates[variant] = {
            "identity": f"{17 + repaired}/25",
            "identity_repaired_failures": f"{repaired}/8",
            "event_consistent_failures": f"{event_consistent}/8",
            "release_within_2": f"{release_hits}/25",
            "false_trustedflight_05_07_08": f"{false_tf}/3",
            "trustedflight_available": f"{available}/25",
            "control_changes": 0,
        }
        scored_cases.append({"variant": variant, "failures": per_case})
    payload = {
        "schema_version": f"{EXPERIMENT_SCHEMA}_SCORE",
        "scope": "burned CLEAN25 only; no production change or fresh claim",
        "sealed_inference_sha256": completion["sha256"],
        "baselines": {
            "frozen_A2": {"identity": "17/25", "release_within_2": "14/25", "false_trustedflight_05_07_08": "0/3"},
            "recovery_V3": v3["aggregates"],
        },
        "aggregates": aggregates,
        "cases": scored_cases,
        "safety": {
            "A2_unchanged": True,
            "tracker_never_direct": True,
            "controls_preserved_by_policy": True,
            "TEST06_TEST07": load(V3 / "GAP_AWARE_TAPNEXT_TEST06_TEST07_REGRESSION_V1.json")["acceptance"],
        },
    }
    save(OUT / "RESULTS.json", payload)
    lines = [
        f"# {REPORT_TITLE}", "",
        "Burned CLEAN25 only. Inference was sealed before GT scoring. No production or frozen artifact changed.", "",
        "| Variant | Identity | Failure event consistency | Release ±2 | False TF 05/07/08 | TF available | Controls |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| Frozen A2 | 17/25 | — | 14/25 | 0/3 | — | — |",
        f"| Recovery V3 greedy | {v3['aggregates']['identity']} | 8/8 | {v3['aggregates']['release_within_2']} | {v3['aggregates']['false_trustedflight_05_07_08']} | {v3['aggregates']['trustedflight_available']} | 0 |",
    ]
    for variant in VARIANTS:
        item = aggregates[variant]
        lines.append(f"| {variant} | {item['identity']} | {item['event_consistent_failures']} | {item['release_within_2']} | {item['false_trustedflight_05_07_08']} | {item['trustedflight_available']} | {item['control_changes']} |")
    lines += ["", "A2 remains the final TrustedFlight authority. Event states condition graph edges and scores but never create direct basketball evidence."]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save(OUT / "ARTIFACT_HASHES.json", {path.name: sha256(path) for path in sorted(OUT.iterdir()) if path.is_file()})
    print(json.dumps(aggregates, ensure_ascii=False, indent=2))


def self_test() -> None:
    class Point:
        def __init__(self, frame: int, x: float, y: float):
            self.frame_index, self.center_x, self.center_y = frame, x, y

    assert predicted_xy((Point(1, 0, 0), Point(2, 2, 3)), 4) == (6.0, 9.0)
    assert predicted_xy((Point(1, 0, 0),), 2) is None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("infer", "score", "self-test"))
    args = parser.parse_args()
    {"infer": infer, "score": score, "self-test": self_test}[args.phase]()
