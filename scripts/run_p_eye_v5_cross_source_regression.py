#!/usr/bin/env python3
"""Run the experimental V5 identity lifecycle on short burned source-shift clips."""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import torch  # Keep the known Windows DLL import order.
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import evaluate_ablation, frozen_release_for_identity, wrist_track_from_x2
from scripts.mine_shot_candidates import DEFAULT_CONFIG, mine
from scripts.run_p_eye_fresh_v4_event_event_tapnext import build_identity, full_pool, track_from_anchor
from scripts.run_p_eye_fresh_v4_interaction_anchor import interaction_anchor
from scripts.run_p_eye_fresh_v4_missing_anchor_pose import dual_wrist_interaction_anchor, event_pose_relations
from scripts.run_p_eye_fresh_v5_flight_lifecycle import extend_after_visibility_loss
from scripts.run_p_eye_frozen_first_pass import appearance_map, preserved_x2_3_identity
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate

TAPNET_SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
TAPNET_CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")
HOOP_CHECKPOINT = Path(r"local/data/tools/external/ShotFormCorrecter/runs/detect/train/weights/best.pt")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def ensure_baseline(benchmark: Path) -> tuple[dict, dict, dict]:
    cache = benchmark / "predictions" / "candidate_pools"
    out = benchmark / "eval" / "A2_BASELINE"
    x1_path = out / "FIRST_PASS_X1.json"
    x2_path = out / "FIRST_PASS_X2_X2_2_BASELINE.json"
    identity_path = out / "FIRST_PASS_X2_3_A2_IDENTITY.json"
    release_path = out / "FIRST_PASS_X2_X2_2.json"
    if not x1_path.is_file():
        predictions = [cache / f"{name}_candidate_pool_v0_appearance_v0.json" for name in (
            "current_general_ball", "release_ball_v2", "rf_detr_medium", "rf_detr_large"
        )]
        run([sys.executable, str(ROOT / "scripts" / "run_p_eye_x1_fusion.py"), "--benchmark", str(benchmark),
             *sum((["--prediction", str(path)] for path in predictions), []), "--output", str(x1_path)])
    if not x2_path.is_file():
        run([sys.executable, str(ROOT / "scripts" / "run_p_eye_x2_release_bridge.py"), "--benchmark", str(benchmark),
             "--fusion", str(x1_path), "--output", str(x2_path)])
    x1, baseline_x2 = load(x1_path), load(x2_path)
    if not identity_path.is_file() or not release_path.is_file():
        decision, identity, release = evaluate_ablation(x1, baseline_x2, "A2", appearance_map(x1))
        identity = identity or preserved_x2_3_identity(x1, decision)
        release = release or copy.deepcopy(baseline_x2)
        save(identity_path, identity)
        save(release_path, release)
        save(out / "A2_DECISION.json", decision)
    return x1, load(release_path), load(identity_path)


def shot_event(benchmark: Path, pose_model: YOLO) -> dict:
    manifest = load(benchmark / "canonical_manifest.json")
    source = {
        "source_id": manifest["benchmark_id"],
        "absolute_path": manifest["source_video"],
        "sha256": manifest["source_video_sha256"],
        "fps": float(manifest["fps"]),
        "frame_count": int(manifest["frame_count"]),
    }
    candidates, summary = mine(source, DEFAULT_CONFIG, pose_model)
    best = max(candidates, key=lambda row: row["proposal_score"], default=None)
    return {"summary": summary, "candidates": candidates, "selected": best}


def event_aligned_release_context(benchmark: Path, baseline_x2: dict, event_frame: int,
                                  anchor_side: str | None, first_frame: int, last_frame: int) -> tuple[dict, bool]:
    """Replace a clearly unrelated persisted pose window with event-local pose only."""
    relations = (baseline_x2.get("human_ball_release") or {}).get("contact_state_sequence") or []
    pose_frames = [int(row["frame"]) for row in relations]
    if pose_frames and min(abs(frame - event_frame) for frame in pose_frames) <= 20:
        return baseline_x2, False
    by_side = event_pose_relations(
        benchmark,
        max(first_frame, event_frame - 20),
        min(last_frame, event_frame + 24),
    )
    side_order = [side for side in (anchor_side, "right", "left") if side in {"left", "right"}]
    for side in dict.fromkeys(side_order):
        if len(by_side[side]) < 5:
            continue
        context = copy.deepcopy(baseline_x2)
        human_ball = context.setdefault("human_ball_release", {})
        human_ball["contact_state_sequence"] = by_side[side]
        human_ball.setdefault("release_search", {})["selected_side"] = side
        human_ball.setdefault("release_pose", {})["shooting_side"] = side
        human_ball["event_local_pose_fallback"] = {
            "used": True,
            "reason": "persisted_pose_window_does_not_overlap_frozen_shot_event",
            "event_frame": event_frame,
            "side": side,
            "window": [by_side[side][0]["frame"], by_side[side][-1]["frame"]],
        }
        return context, True
    return baseline_x2, False


def hoop_evidence(benchmark: Path, event_frame: int, hoop_model: YOLO) -> dict:
    manifest = load(benchmark / "canonical_manifest.json")
    last = int(manifest["frame_count"]) - 1
    samples = sorted({max(0, event_frame - 20), event_frame, min(last, event_frame + 30)})
    frames = benchmark / "frames"
    results = hoop_model.predict([str(frames / f"frame_{frame:06d}.jpg") for frame in samples], verbose=False, device="cpu")
    boxes = []
    for frame, result in zip(samples, results):
        for xyxy, cls, confidence in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
            if int(cls) == 1:
                boxes.append({"frame": frame, "xyxy": xyxy, "confidence": confidence})
    if not boxes:
        return {"hoop_xyxy": None, "samples": [], "status": "WITHHELD"}
    xyxy = [sorted(row["xyxy"][index] for row in boxes)[len(boxes) // 2] for index in range(4)]
    return {"hoop_xyxy": xyxy, "samples": boxes, "status": "AVAILABLE_RESEARCH_ONLY_LICENSE_UNCLEAR"}


def render(benchmark: Path, identity: dict, hoop: dict, destination: Path, trusted_status: str) -> None:
    manifest = load(benchmark / "canonical_manifest.json")
    fps = float(manifest["fps"])
    width, height = int(manifest["width_px"]), int(manifest["height_px"])
    track = {int(row["frame_index"]): row for row in identity.get("track") or []}
    terminal = (identity.get("recovery_v5_flight_lifecycle") or {}).get("terminal_frame")
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    capture = cv2.VideoCapture(manifest["source_video"])
    frame = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        row = track.get(frame)
        if row is not None:
            x, y = round(row["center_x_px"]), round(row["center_y_px"])
            cv2.circle(image, (x, y), 13, (0, 165, 255), 3, cv2.LINE_AA)
            cv2.putText(image, "V5 IDENTITY CANDIDATE", (max(4, x - 70), max(18, y - 18)), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 165, 255), 2)
        if hoop.get("hoop_xyxy"):
            x1, y1, x2, y2 = map(round, hoop["hoop_xyxy"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 180, 0), 2)
        if terminal is not None and frame >= terminal:
            cv2.putText(image, "IDENTITY TERMINATED AT RIM/OOV", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
        if trusted_status != "AVAILABLE":
            cv2.putText(image, "TRUSTED FLIGHT WITHHELD BY A2 FINAL GATE", (12, height - 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 2)
        writer.write(image)
        frame += 1
    capture.release()
    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmarks", nargs="+", type=Path)
    parser.add_argument("--event-frame", type=int, help="Frozen parent-video proposal frame in local clip coordinates (single benchmark only).")
    parser.add_argument("--event-map", type=Path, help="Prediction-blind parent proposals mapped into local clip coordinates.")
    args = parser.parse_args()
    if args.event_frame is not None and args.event_map is not None:
        parser.error("use only one of --event-frame and --event-map")
    if args.event_frame is not None and len(args.benchmarks) != 1:
        parser.error("--event-frame requires exactly one benchmark")
    event_map = ({row["benchmark"]: row for row in load(args.event_map)["cases"]}
                 if args.event_map is not None else {})
    pose_model = YOLO(str(ROOT / "yolo11n-pose.pt"))
    hoop_model = YOLO(str(HOOP_CHECKPOINT))
    tracker = None
    rows = []
    for benchmark in args.benchmarks:
        benchmark = benchmark.resolve()
        x1, x2, a2_identity = ensure_baseline(benchmark)
        a2_decision = load(benchmark / "eval" / "A2_BASELINE" / "A2_DECISION.json")
        mapped_event = event_map.get(benchmark.name)
        event = ({"summary": {"source": "frozen_parent_video_proposal"}, "candidates": [],
                  "selected": mapped_event or {"proposal_peak_frame": args.event_frame}}
                 if mapped_event is not None or args.event_frame is not None else shot_event(benchmark, pose_model))
        selected = event["selected"]
        if selected is None:
            result = {"benchmark": benchmark.name, "status": "WITHHELD_NO_SHOT_EVENT",
                      "a2_baseline_status": a2_decision.get("trusted_flight_status")}
            save(benchmark / "eval" / "V5_CROSS_SOURCE" / "RESULT.json", result)
            rows.append(result)
            continue
        event_frame = int(selected["proposal_peak_frame"])
        anchor, anchor_evidence = interaction_anchor(x1, x2, event_frame)
        if anchor is None:
            anchor, anchor_evidence = dual_wrist_interaction_anchor(benchmark, x1, event_frame)
        if anchor is None:
            result = {"benchmark": benchmark.name, "status": "WITHHELD_NO_DIRECT_HAND_BALL_ANCHOR",
                      "event": event, "anchor_evidence": anchor_evidence,
                      "a2_baseline_status": a2_decision.get("trusted_flight_status")}
            save(benchmark / "eval" / "V5_CROSS_SOURCE" / "RESULT.json", result)
            rows.append(result)
            continue
        # The third tuple item controls the identity search window. It must be
        # the frozen parent-video event, never X2's possibly mis-associated pose peak.
        anchor = (anchor[0], anchor[1], event_frame, anchor[3])
        pools = full_pool(x1)
        out = benchmark / "eval" / "V5_CROSS_SOURCE"
        trace_path = out / "TAPNEXT_TRACE.json"
        if trace_path.is_file():
            trace = {int(frame): row for frame, row in load(trace_path).items()}
        else:
            if tracker is None:
                sys.path.insert(0, str(TAPNET_SOURCE))
                from tapnet.tapnextpp.votsp2026.model import TAPNextPP
                tracker = TAPNextPP.from_checkpoint(TAPNET_CHECKPOINT, device="cpu", input_resolution=256)
            trace = track_from_anchor(tracker, benchmark / "frames", anchor, max(pools))
            save(trace_path, {str(frame): row for frame, row in trace.items()})
        v4_identity, v4_detail = build_identity(x1, x2, pools, anchor, trace)
        first_lost = next((row["frame"] for row in v4_detail if row.get("status") == "OUT_OF_VIEW_OR_TRACKER_NOT_VISIBLE"), None)
        hoop = hoop_evidence(benchmark, event_frame, hoop_model)
        release_context, event_pose_fallback = event_aligned_release_context(
            benchmark, x2, event_frame, anchor_evidence.get("anchor_wrist_side"), min(pools), max(pools)
        )
        _, lifecycle_wrists = wrist_track_from_x2(release_context)
        baseline_release_frame = (x2.get("summary") or {}).get("strict_release_frame")
        phase_start_frame = (min(event_frame, int(baseline_release_frame))
                             if baseline_release_frame is not None and abs(int(baseline_release_frame) - event_frame) <= 24
                             else event_frame)
        identity, detail, terminal = extend_after_visibility_loss(
            x1, v4_identity, pools, event_frame, first_lost, hoop["hoop_xyxy"], lifecycle_wrists, phase_start_frame
        )
        save(out / "IDENTITY.json", identity)
        save(out / "EVENT.json", event)
        save(out / "HOOP.json", hoop)
        try:
            final_release, release_attempt = frozen_release_for_identity(identity, release_context)
            release_recomputed = True
        except (KeyError, TypeError, ValueError):
            final_release, release_attempt = x2, None
            release_recomputed = False
        save(out / "RELEASE.json", final_release)
        final_gate = tf_gate(identity, final_release)
        final_status = "V5_APPLIED" if final_gate["status"] == "AVAILABLE" else "WITHHELD_A2_FINAL_GATE"
        render(benchmark, identity, hoop, out / "V5_OVERLAY.mp4", final_gate["status"])
        result = {
            "benchmark": benchmark.name,
            "status": final_status,
            "a2_baseline_status": a2_decision.get("trusted_flight_status"),
            "a2_final_gate": final_gate,
            "baseline_strict_release_frame": (x2.get("summary") or {}).get("strict_release_frame"),
            "final_strict_release_frame": (final_release.get("summary") or {}).get("strict_release_frame"),
            "release_recomputed_for_identity": release_recomputed,
            "event_local_pose_fallback": event_pose_fallback,
            "event_frame": event_frame,
            "lifecycle_phase_start_frame": phase_start_frame,
            "anchor_frame": anchor[0],
            "anchor_candidate_id": anchor[1].observation_id,
            "a2_baseline_track_frames": len(a2_identity.get("track") or []),
            "v5_track_frames": len(identity.get("track") or []),
            "first_tracker_not_visible": first_lost,
            "tracker_drift_veto_frame": (identity.get("recovery_v5_flight_lifecycle") or {}).get("tracker_drift_veto_frame"),
            "rim_arrival_frame": (identity.get("recovery_v5_flight_lifecycle") or {}).get("rim_arrival_frame"),
            "terminal_frame": terminal,
            "direct_post_loss_frames": [row["frame"] for row in detail if row.get("status", "").startswith("DIRECT_")],
            "ground_truth_read": False,
            "production_eligible": False,
        }
        save(out / "RESULT.json", result)
        rows.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    summary_path = args.benchmarks[0].resolve().parent / "V5_CROSS_SOURCE_SUMMARY.json"
    prior = load(summary_path).get("cases", []) if summary_path.is_file() else []
    merged = {row["benchmark"]: row for row in prior}
    merged.update({row["benchmark"]: row for row in rows})
    save(summary_path, {"cases": list(merged.values()), "ground_truth_read": False, "production_eligible": False})


if __name__ == "__main__":
    main()
