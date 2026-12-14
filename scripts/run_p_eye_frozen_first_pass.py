#!/usr/bin/env python3
"""Fail-fast orchestration of the frozen P-EYE X1 -> X4 first-pass pipeline."""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
FINAL_NAMES = ("FIRST_PASS_X1.json", "FIRST_PASS_X2_X2_2.json", "FIRST_PASS_X3_X3_7.json", "FIRST_PASS_X4_X4_7.json", "FIRST_PASS_SUMMARY.json")
FROZEN_METHOD = "P-EYE-FROZEN-X1-X2.2-X3.7-X4.7"
FROZEN_METHOD_X2_3_A2 = "P-EYE-FROZEN-X1-X2.3-A2-X2.2-X3.7-X4.7"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def compatible(path: Path, benchmark_id: str, source_hash: str) -> bool:
    try:
        payload = load_json(path)
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("benchmark_id") == benchmark_id and payload.get("source_video_sha256") == source_hash


def add_provenance(path: Path, manifest: dict[str, Any], stage: str, method_identifier: str = FROZEN_METHOD) -> None:
    payload = load_json(path)
    payload["first_pass_provenance"] = {
        "benchmark_id": manifest["benchmark_id"],
        "source_unit": manifest.get("source_unit"),
        "source_video": manifest["source_video"],
        "source_video_sha256": manifest["source_video_sha256"],
        "case_video": manifest.get("case_video", manifest["source_video"]),
        "case_video_sha256": manifest.get("case_video_sha256", manifest["source_video_sha256"]),
        "parent_source_video": manifest.get("parent_source_video", manifest.get("source_path")),
        "parent_source_video_sha256": manifest.get("parent_source_video_sha256"),
        "stage": stage,
        "frozen_method_identifier": method_identifier,
    }
    save_json(path, payload)


def summary_from_outputs(manifest: dict[str, Any], candidates: dict[str, Path], finals: dict[str, Path], method_identifier: str, x2_3: dict[str, Any] | None = None) -> dict[str, Any]:
    candidate_counts = {name: load_json(path).get("summary", {}).get("candidate_count") for name, path in candidates.items()}
    x1, x2, x3, x4 = (load_json(finals[name]) for name in ("x1", "x2", "x3", "x4"))
    x1_summary, x2_summary = x1.get("summary", {}), x2.get("summary", {})
    x3_summary, x4_summary = x3.get("summary", {}), x4.get("summary", {})
    track = x1.get("track") or []
    taxonomy = classify_failure(candidate_counts, x1_summary, x2_summary, x3_summary, x4_summary, x2_3)
    return {
        "benchmark_id": manifest["benchmark_id"],
        "source_unit": manifest.get("source_unit"),
        "source_hash": manifest["source_video_sha256"],
        "case_hash": manifest.get("case_video_sha256", manifest["source_video_sha256"]),
        "method_identifier": method_identifier,
        "frozen_method_identifier": method_identifier,
        "candidate_counts": candidate_counts,
        "x1": {
            "candidate_counts": candidate_counts,
            "selected_observations": x1_summary.get("selected_observed_frames"),
            "track_status": "AVAILABLE" if track else "INSUFFICIENT_DATA",
            "track_range": [x1_summary.get("track_start_frame"), x1_summary.get("track_end_frame")],
        },
        "x2_3": x2_3,
        "x2_2": {
            "pose_release": x2_summary.get("pose_only_release_frame"),
            "last_likely_contact": x2_summary.get("last_likely_contact_frame"),
            "strict_release": {"frame": x2_summary.get("strict_release_frame"), "status": x2_summary.get("strict_release_status")},
            "release_epoch": {"status": x2_summary.get("release_epoch_status"), "frames": x2_summary.get("release_epoch_frames")},
            "trusted_flight": {"status": x2_summary.get("trusted_flight_status"), "frames": x2_summary.get("trusted_flight_frames")},
        },
        "x2_strict_release": {"frame": x2_summary.get("strict_release_frame"), "status": x2_summary.get("strict_release_status")},
        "release_epoch": {"status": x2_summary.get("release_epoch_status"), "frames": x2_summary.get("release_epoch_frames")},
        "x3_trusted_flight": {"status": x3_summary.get("trusted_flight_x3_status"), "frames": x3_summary.get("trusted_flight_x3_frames")},
        "x4_trusted_flight": {"status": x4_summary.get("trusted_flight_x4_status"), "frames": x4_summary.get("trusted_flight_x4_frames")},
        "changed_frames": {"x3_from_x1": x3_summary.get("changed_from_x1_frame_count"), "x4_from_x3": x4_summary.get("changed_from_x3_frame_count")},
        "interpolated_frames": {"x1": x1_summary.get("interpolated_frames"), "x4": x4_summary.get("interpolated_x4_frame_count")},
        "quarantine_frames": {"kinematic": x4_summary.get("kinematic_outlier_quarantine_frame_count"), "static_island": x4_summary.get("static_island_quarantine_frame_count")},
        "candidate_rescue_frames": x4_summary.get("bidirectional_candidate_rescue_frame_count"),
        "interaction_guard_frames": x4_summary.get("interaction_event_guard_frame_count"),
        "x4": {
            "trusted_flight": {"status": x4_summary.get("trusted_flight_x4_status"), "frames": x4_summary.get("trusted_flight_x4_frames")},
            "interpolation": x4_summary.get("interpolated_x4_frame_count"),
            "quarantine": {
                "kinematic": x4_summary.get("kinematic_outlier_quarantine_frame_count"),
                "static_island": x4_summary.get("static_island_quarantine_frame_count"),
            },
            "candidate_rescue": x4_summary.get("bidirectional_candidate_rescue_frame_count"),
            "interaction_guard": x4_summary.get("interaction_event_guard_frame_count"),
            "status": x4_summary.get("trusted_flight_x4_status"),
        },
        "failure_reasons": [reason for reason in (
            (x2.get("human_ball_release") or {}).get("strict_release", {}).get("reason"),
            x4_summary.get("reason"),
        ) if reason],
        "first_pass_valid": True,
        "verdict": "PASS" if taxonomy is None else "FAIL",
        "failure_taxonomy": taxonomy,
    }


def classify_failure(candidate_counts: dict[str, Any], x1: dict[str, Any], x2: dict[str, Any], x3: dict[str, Any], x4: dict[str, Any], x2_3: dict[str, Any] | None) -> str | None:
    if not candidate_counts or all(not count for count in candidate_counts.values()):
        return "DETECTOR_RECALL"
    if not x1.get("selected_observed_frames"):
        return "X1_IDENTITY"
    if x2_3 and x2_3.get("rescue_triggered") and x2_3.get("failure_reason"):
        return "X2_3_RESCUE"
    if x2.get("pose_only_release_frame") is None:
        return "POSE"
    if x2.get("strict_release_status") != "ok":
        return "HUMAN_BALL_RELEASE"
    if x3.get("trusted_flight_x3_status") != "AVAILABLE":
        return "X3_STATE_AWARE"
    if x4.get("trusted_flight_x4_status") != "AVAILABLE":
        return "X4_TRAJECTORY"
    return None


def appearance_map(x1: dict[str, Any]) -> dict[str, tuple[float, ...]]:
    from backend.basketball_eye_fusion import FusionConfig, build_candidate_pool, build_observation_frames

    paths = [Path(path) for path in x1.get("input_predictions") or []]
    payloads = [load_json(path) for path in paths]
    config = (x1.get("method") or {}).get("config") or {}
    frames = build_observation_frames(
        build_candidate_pool(payloads),
        FusionConfig(product_spatial_grouping=bool(config.get("product_spatial_grouping"))),
    )
    return {candidate.observation_id: candidate.appearance for candidates in frames.values() for candidate in candidates if candidate.appearance is not None}


def preserved_x2_3_identity(x1: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    output = copy.deepcopy(x1)
    output["x2_3_identity_rescue"] = {
        "triggered": bool(decision.get("rescue_triggered")),
        "trigger_reason": decision.get("trigger_reason"),
        "rescue_outcome": "FAILED_PRESERVED_X1" if decision.get("rescue_triggered") else "NOT_TRIGGERED_PRESERVED_X1",
        "selected_side": None,
        "rescued_frames": [],
        "preserved_x1_frames": len(output.get("track") or []),
        "ablation": "A2",
    }
    output["summary"] = {**(output.get("summary") or {}), "x2_3_changed_frame_count": 0}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one immutable frozen P-EYE first pass.")
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume only a matching interrupted run state.")
    parser.add_argument("--cache-only", action="store_true", help="Export detector and appearance cache only; do not create first-pass results.")
    parser.add_argument("--x2-3-a2", action="store_true", help="Insert the frozen X2.3 A2 identity stage before the unchanged X2.2 decoder output.")
    parser.add_argument("--stop-after-x2", action="store_true", help="Stop after producing X1, X2.3 A2 identity, and X2 for product consumers.")
    parser.add_argument("--skip-visualization", action="store_true", help="Skip research-only video and keyframe rendering.")
    parser.add_argument("--shared-appearance-pass", action="store_true", help="Augment all detector pools in one process with a shared frame cache.")
    parser.add_argument("--shared-rfdetr-pass", action="store_true", help="Run both RF-DETR variants sequentially in one process.")
    parser.add_argument("--product-spatial-grouping", action="store_true", help="Keep nearby distinct balls and duplicate detector votes separate in the product; leave the frozen research method unchanged.")
    args = parser.parse_args()
    benchmark = args.benchmark.resolve()
    output_dir = (args.output_dir or benchmark / "predictions").resolve()
    manifest = load_json(benchmark / "canonical_manifest.json")
    benchmark_id, source_hash = manifest["benchmark_id"], manifest["source_video_sha256"]
    method_identifier = FROZEN_METHOD_X2_3_A2 if args.x2_3_a2 else FROZEN_METHOD
    if args.product_spatial_grouping:
        method_identifier += "+PRODUCT-SPATIAL-GROUPING-V1"
    state_name = "SOURCE_CACHE_RUN_STATE.json" if args.cache_only else "FIRST_PASS_RUN_STATE.json"
    state_path, log_path = output_dir / state_name, output_dir / ("SOURCE_CACHE_RUN.log" if args.cache_only else "FIRST_PASS_RUN.log")
    final_paths = {"x1": output_dir / FINAL_NAMES[0], "x2": output_dir / FINAL_NAMES[1], "x3": output_dir / FINAL_NAMES[2], "x4": output_dir / FINAL_NAMES[3]}
    baseline_x2_path = output_dir / "FIRST_PASS_X2_X2_2_BASELINE.json"
    x2_3_identity_path = output_dir / "FIRST_PASS_X2_3_A2_IDENTITY.json"
    if not args.cache_only and not args.resume and any((output_dir / name).exists() for name in FINAL_NAMES):
        raise FileExistsError("Refusing to overwrite an existing FIRST_PASS artifact; use --resume only for a matching interrupted run.")
    state: dict[str, Any] = {"benchmark_id": benchmark_id, "source_video_sha256": source_hash, "method_identifier": method_identifier, "cache_only": args.cache_only, "steps": {}}
    if args.resume and state_path.is_file():
        state = load_json(state_path)
        if state.get("benchmark_id") != benchmark_id or state.get("source_video_sha256") != source_hash or bool(state.get("cache_only")) != args.cache_only:
            raise RuntimeError("Resume state belongs to a different benchmark, source, or run type")
        if state.get("method_identifier") != method_identifier:
            raise RuntimeError("Resume state uses a different fusion method")
    elif args.resume:
        raise FileNotFoundError(f"No matching interrupted-run state: {state_path}")
    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_json(state_path, state)
    candidate_dir = output_dir / ("candidate_pools" if args.cache_only else "FIRST_PASS_CANDIDATES")
    raw = {name: candidate_dir / f"{name}_candidate_pool_v0.json" for name in ("current_general_ball", "release_ball_v2", "rf_detr_medium", "rf_detr_large")}
    augmented = {name: path.with_name(path.stem + "_appearance_v0.json") for name, path in raw.items()}

    def run_step(name: str, command: list[str], outputs: list[Path], stage: str) -> None:
        completed = state.get("steps", {}).get(name, {}).get("status") == "completed"
        if args.resume and completed and all(compatible(path, benchmark_id, source_hash) for path in outputs):
            print(f"STEP {name}: already completed; resume verified")
            return
        print(f"STEP {name}")
        print("  " + subprocess.list2cmdline(command))
        if args.dry_run:
            return
        started = time.perf_counter()
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\nSTEP {name}\n{json.dumps(command)}\n")
            log.flush()
            subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
        for output in outputs:
            if not compatible(output, benchmark_id, source_hash):
                raise RuntimeError(f"{name} did not create a compatible artifact: {output}")
            add_provenance(output, manifest, stage, method_identifier)
        state.setdefault("steps", {})[name] = {"status": "completed", "outputs": [str(path) for path in outputs], "completed_at": time.time(), "duration_seconds": round(time.perf_counter() - started, 4)}
        save_json(state_path, state)

    py = sys.executable
    try:
        run_step("validate_benchmark", [py, str(SCRIPTS / "validate_p_eye_benchmark.py"), "--benchmark", str(benchmark)], [], "benchmark_validation")
        run_step("yolo_candidate_pools", [py, str(SCRIPTS / "run_p_eye_x1_yolo_candidate_pool.py"), "--benchmark", str(benchmark), "--models", "current_general_ball", "release_ball_v2", "--device", args.device, "--output-dir", str(candidate_dir)], [raw["current_general_ball"], raw["release_ball_v2"]], "detector_candidate_pool")
        if args.shared_rfdetr_pass:
            run_step("rf_detr_candidate_pools", [py, str(SCRIPTS / "run_p_eye_x1_rfdetr_candidate_pool.py"), "--benchmark", str(benchmark), "--variant", "medium", "--variant", "large", "--output-dir", str(candidate_dir)], [raw["rf_detr_medium"], raw["rf_detr_large"]], "detector_candidate_pool")
        else:
            for variant in ("medium", "large"):
                run_step(f"rf_detr_{variant}_candidate_pool", [py, str(SCRIPTS / "run_p_eye_x1_rfdetr_candidate_pool.py"), "--benchmark", str(benchmark), "--variant", variant, "--output-dir", str(candidate_dir)], [raw[f"rf_detr_{variant}"]], "detector_candidate_pool")
        if args.shared_appearance_pass:
            appearance_args = sum(
                (["--prediction", str(raw[name]), "--output", str(augmented[name])] for name in raw),
                [],
            )
            run_step(
                "appearance_all",
                [py, str(SCRIPTS / "augment_p_eye_appearance_v0.py"), "--benchmark", str(benchmark), *appearance_args],
                list(augmented.values()),
                "appearance_augmentation",
            )
        else:
            for name in raw:
                run_step(f"appearance_{name}", [py, str(SCRIPTS / "augment_p_eye_appearance_v0.py"), "--benchmark", str(benchmark), "--prediction", str(raw[name]), "--output", str(augmented[name])], [augmented[name]], "appearance_augmentation")
        if args.cache_only:
            if args.dry_run:
                print("DRY RUN: cache-only plan complete")
                return
            cache_summary = {"benchmark_id": benchmark_id, "source_video_sha256": source_hash, "frozen_method_identifier": "P-EYE-FROZEN-DETECTOR-APPEARANCE-CACHE", "candidate_counts": {name: load_json(path).get("summary", {}).get("candidate_count") for name, path in augmented.items()}, "cache_valid": True}
            save_json(output_dir / "SOURCE_CACHE_SUMMARY.json", cache_summary)
            state["status"] = "SUCCESS"
            save_json(state_path, state)
            print(json.dumps(cache_summary, ensure_ascii=False))
            return
        run_step("x1_fusion", [py, str(SCRIPTS / "run_p_eye_x1_fusion.py"), "--benchmark", str(benchmark), *sum((["--prediction", str(augmented[name])] for name in augmented), []), "--output", str(final_paths["x1"]), *(["--product-spatial-grouping"] if args.product_spatial_grouping else [])], [final_paths["x1"]], "x1_fusion")
        identity_path = final_paths["x1"]
        x2_3_summary = None
        if args.x2_3_a2:
            run_step("x2_2_baseline", [py, str(SCRIPTS / "run_p_eye_x2_release_bridge.py"), "--benchmark", str(benchmark), "--fusion", str(final_paths["x1"]), "--output", str(baseline_x2_path)], [baseline_x2_path], "x2_2_baseline_for_x2_3_trigger")
            print("STEP x2_3_a2")
            if not args.dry_run:
                from backend.p_eye_pre_release_identity_rescue import evaluate_ablation

                x1_payload, baseline_x2 = load_json(final_paths["x1"]), load_json(baseline_x2_path)
                x2_3_summary, identity, release = evaluate_ablation(x1_payload, baseline_x2, "A2", appearance_map(x1_payload))
                identity = identity or preserved_x2_3_identity(x1_payload, x2_3_summary)
                release = release or copy.deepcopy(baseline_x2)
                rescue_details = identity.get("x2_3_identity_rescue") or {}
                release_search = (baseline_x2.get("human_ball_release") or {}).get("release_search") or {}
                x2_3_summary.update({
                    "preserved_frames": rescue_details.get("preserved_x1_frames", len(identity.get("track") or [])),
                    "selected_side": rescue_details.get("selected_side") or release_search.get("selected_side") or release_search.get("pose_preferred_side"),
                    "identity_continuity": x2_3_summary.get("identity_continuity") or rescue_details.get("temporal_score"),
                    "original_score": rescue_details.get("original_hypothesis_score"),
                    "rescued_score": rescue_details.get("selected_hypothesis_score"),
                    "score_margin": rescue_details.get("score_margin"),
                })
                release["x2_3_identity_contract"] = {
                    "ablation": "A2",
                    "rescue_triggered": bool(x2_3_summary.get("rescue_triggered")),
                    "rescue_applied": bool(x2_3_summary.get("rescue_triggered")) and not bool(x2_3_summary.get("failure_reason")),
                    "decoder_changed": False,
                    "contact_thresholds_changed": False,
                    "persistence_changed": False,
                }
                save_json(x2_3_identity_path, identity)
                save_json(final_paths["x2"], release)
                add_provenance(x2_3_identity_path, manifest, "x2_3_a2_identity", method_identifier)
                add_provenance(final_paths["x2"], manifest, "unchanged_x2_2_after_x2_3_a2", method_identifier)
                state.setdefault("steps", {})["x2_3_a2"] = {"status": "completed", "outputs": [str(x2_3_identity_path), str(final_paths["x2"])], "decision": x2_3_summary, "completed_at": time.time()}
                save_json(state_path, state)
            identity_path = x2_3_identity_path
        else:
            run_step("x2_2_release", [py, str(SCRIPTS / "run_p_eye_x2_release_bridge.py"), "--benchmark", str(benchmark), "--fusion", str(final_paths["x1"]), "--output", str(final_paths["x2"])], [final_paths["x2"]], "x2_2_release")
        if args.stop_after_x2:
            if args.dry_run:
                print("DRY RUN: stop-after-x2 plan complete")
                return
            state["status"] = "SUCCESS"
            state["stopped_after"] = "x2_3_a2" if args.x2_3_a2 else "x2_2_release"
            state.pop("failure_reason", None)
            save_json(state_path, state)
            return
        run_step("x3_7_state_aware", [py, str(SCRIPTS / "run_p_eye_x3_state_aware_fusion.py"), "--benchmark", str(benchmark), "--x1", str(identity_path), "--x2", str(final_paths["x2"]), "--output", str(final_paths["x3"])], [final_paths["x3"]], "x3_7_state_aware_fusion")
        run_step("x4_7_trajectory", [py, str(SCRIPTS / "run_p_eye_x4_trajectory_kinematic_identity.py"), "--benchmark", str(benchmark), "--x1", str(identity_path), "--x2", str(final_paths["x2"]), "--x3", str(final_paths["x3"]), "--output", str(final_paths["x4"])], [final_paths["x4"]], "x4_7_trajectory_kinematic_identity")
        if args.dry_run:
            print("DRY RUN: first-pass plan complete")
            return
        summary = summary_from_outputs(manifest, augmented, final_paths, method_identifier, x2_3_summary)
        save_json(output_dir / FINAL_NAMES[4], summary)
        if args.x2_3_a2 and not args.skip_visualization:
            video = output_dir / "TEST07_FIRST_PASS_X2_3_A2.mp4"
            keyframes = output_dir / "TEST07_FIRST_PASS_KEYFRAMES.png"
            print("STEP visualization")
            started = time.perf_counter()
            with log_path.open("a", encoding="utf-8") as log:
                command = [py, str(SCRIPTS / "render_p_eye_x2_3_before_after.py"), "--baseline-x1", str(final_paths["x1"]), "--rescued-x1", str(identity_path), "--release", str(final_paths["x2"]), "--x4", str(final_paths["x4"]), "--output", str(video), "--keyframes", str(keyframes)]
                log.write(f"\nSTEP visualization\n{json.dumps(command)}\n")
                log.flush()
                subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
            if not video.is_file() or not keyframes.is_file():
                raise RuntimeError("Visualization did not create both permanent artifacts")
            state.setdefault("steps", {})["visualization"] = {"status": "completed", "outputs": [str(video), str(keyframes)], "completed_at": time.time(), "duration_seconds": round(time.perf_counter() - started, 4)}
        state["status"] = "SUCCESS"
        state.pop("failure_reason", None)
        save_json(state_path, state)
        print(json.dumps(summary, ensure_ascii=False))
    except Exception as error:
        if not args.dry_run:
            state["status"] = "FAILED"
            state["failure_reason"] = f"{type(error).__name__}: {error}"
            save_json(state_path, state)
        print(f"FAILED: {type(error).__name__}: {error}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
