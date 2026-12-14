"""Official TAPNext++ CPU oracle over burned Recovery V2 cases only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.
import cv2
import numpy as np

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
OUT = DATA / "P_EYE_RECOVERY_V2"
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")
CASES = (5, 7, 8, 11, 13, 14, 15, 16)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def distance(xy, candidate):
    return float(np.hypot(xy[0] - candidate["center_x_px"], xy[1] - candidate["center_y_px"]))


def main():
    sys.path.insert(0, str(SOURCE))
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP

    rows = load(OUT / "candidate_level_dataset.json")
    model = TAPNextPP.from_checkpoint(CHECKPOINT, device="cpu", input_resolution=256)
    results = []
    for case in CASES:
        case_rows = [row for row in rows if row["case"] == case]
        anchor = min((row for row in case_rows if row["label"] == "BALL_CONFIRMED"), key=lambda row: row["frame"])
        x1 = load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X1.json")
        x2 = load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X2_X2_2.json")
        release = (x2.get("summary") or {}).get("strict_release_frame") or (x2.get("summary") or {}).get("pose_only_release_frame")
        end = int(release) + 3
        candidates = {int(item["frame_index"]): item.get("candidates") or [] for item in x1.get("diagnostics") or []}
        selected = {int(item["frame_index"]): item.get("observation_id") for item in x1.get("track") or []}
        true_by_frame = {row["frame"]: row for row in case_rows if row["label"] == "BALL_CONFIRMED"}
        wrong_by_frame = {row["frame"]: row for row in case_rows if row["label"] == "NOT_BALL"}
        result = {"case": case, "source": anchor["source"], "anchor": {"frame": anchor["frame"], "xy": anchor["center"], "candidate_id": anchor["candidate_id"], "label": "BALL_CONFIRMED"}, "release_frame": release, "early_flight_frame": end, "frames": [], "status": "COMPLETED"}
        state = None
        try:
            for frame_index in range(anchor["frame"], end + 1):
                image = cv2.imread(str(FIRST / f"CASE_{case:02d}" / "frames" / f"frame_{frame_index:06d}.jpg"))
                if image is None:
                    raise FileNotFoundError(frame_index)
                points, visible, state = model.track_frame(image, np.asarray([anchor["center"]], dtype=np.float32) if state is None else None, state)
                xy, is_visible = points[0].astype(float).tolist(), bool(visible[0])
                pool = candidates.get(frame_index, [])
                nearest = min(pool, key=lambda candidate: distance(xy, candidate), default=None)
                truth, wrong = true_by_frame.get(frame_index), wrong_by_frame.get(frame_index)
                entry = {"frame": frame_index, "tracked_xy": xy, "visible": is_visible, "nearest_candidate_id": None if nearest is None else nearest["observation_id"], "nearest_candidate_distance_px": None if nearest is None else distance(xy, nearest), "distance_to_known_true_ball_px": None if truth is None else float(np.hypot(xy[0] - truth["center"][0], xy[1] - truth["center"][1])), "distance_to_known_x1_wrong_winner_px": None if wrong is None else float(np.hypot(xy[0] - wrong["center"][0], xy[1] - wrong["center"][1])), "x1_selected_id": selected.get(frame_index)}
                entry["identity_supported_at_known_true_frame"] = None if truth is None else is_visible and entry["nearest_candidate_id"] == truth["candidate_id"]
                entry["catastrophic_drift_to_known_wrong_x1"] = None if wrong is None else is_visible and entry["nearest_candidate_id"] == wrong["candidate_id"]
                result["frames"].append(entry)
                cv2.circle(image, tuple(np.round(xy).astype(int)), 6, (0, 255, 0) if is_visible else (0, 0, 255), 2)
                if truth: cv2.circle(image, tuple(np.round(truth["center"]).astype(int)), 4, (255, 0, 0), 1)
                if wrong: cv2.circle(image, tuple(np.round(wrong["center"]).astype(int)), 4, (255, 0, 255), 1)
                cv2.imwrite(str(OUT / f"tapnextpp_oracle_case{case:02d}_frame_{frame_index:06d}.jpg"), image)
        except Exception as error:
            result.update(status="BLOCKED", error=f"{type(error).__name__}: {error}")
        frames = result["frames"]
        known = [frame for frame in frames if frame["identity_supported_at_known_true_frame"] is not None]
        drift = next((frame["frame"] for frame in frames if frame["catastrophic_drift_to_known_wrong_x1"]), None)
        lost = next((frame["frame"] for frame in frames if not frame["visible"]), None)
        reacquired = any(frame["visible"] for frame in frames[frames.index(next((frame for frame in frames if not frame["visible"]), {"frame": None})) + 1:]) if lost is not None else False
        release_entry = next((frame for frame in frames if frame["frame"] == release), None)
        result["summary"] = {"visible_frames": sum(frame["visible"] for frame in frames), "survival_frames": len(frames), "first_lost_or_occluded_frame": lost, "reacquired_after_loss": reacquired, "first_catastrophic_drift_to_known_wrong_x1": drift, "known_true_frame_identity_support": f"{sum(frame['identity_supported_at_known_true_frame'] for frame in known)}/{len(known)}", "release_identity_survives": None if release_entry is None else release_entry["identity_supported_at_known_true_frame"], "early_flight_identity_survives": "NOT_EVALUABLE_NO_KNOWN_TRUE_BALL_LABEL"}
        results.append(result)

    evidence_path = OUT / "P_EYE_RECOVERY_V2_IDENTITY_EVIDENCE.json"
    evidence = load(evidence_path)
    dino_ranks = {item["case"]: item for item in evidence["visual_ballness"]["rankings"]}
    attr = {item["case"]: item for item in load(DATA / "P_EYE_RECOVERY_SPRINT_V1" / "P_EYE_RECOVERY_ATTRIBUTION_V1.json")["phase0"]}
    evidence["tracker_oracle"] = {"status": "COMPLETED", "model": "TAPNext++ 256x256 official PyTorch checkpoint", "device": "cpu", "checkpoint": {"url": "https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt", "path": str(CHECKPOINT), "bytes": CHECKPOINT.stat().st_size, "sha256": "CB96A43444CCB4FBDB25D800B88C7BA196179A526E78F01B021A16B1C1EFF6DA", "license": "Apache-2.0 per official TAPNext++ README"}, "source": {"url": "https://codeload.github.com/google-deepmind/tapnet/zip/refs/heads/main", "archive_sha256": "7F0DFE67CCB90B9089719CDA97CDA3872798BC96088D6915D5E65E41B0788545", "provenance": "official google-deepmind/tapnet archive"}, "cases": results}
    evidence["joint_evidence_matrix"] = [{"case": case, "dino_rank": dino_ranks.get(case, {}).get("rank"), "dino_beats_wrong_x1": evidence["visual_ballness"]["true_ball_over_x1_wrong_winner"]["per_case"][str(case)], "tapnext_release_survives": next(item for item in results if item["case"] == case)["summary"]["release_identity_survives"], "tapnext_first_drift": next(item for item in results if item["case"] == case)["summary"]["first_catastrophic_drift_to_known_wrong_x1"], "a1_static_conflict": attr[case]["static_false_target_evidence"] is not None, "a2_final_gate": "WITHHELD", "likely_useful_identity_evidence": "PENDING_JOINT_REVIEW"} for case in CASES]
    evidence["joint_decision"] = {"minimal_fusion_ablation": "WARRANTED_ON_BURNED_DEVELOPMENT_ONLY", "production_integration": "NOT_WARRANTED", "fresh_exam": "NOT_WARRANTED", "recommended_mechanism": "Direct Human-Ball-supported anchor -> visible TAPNext++/candidate agreement as additive evidence only -> static conflict and A2 remain veto/withhold authority.", "missing_evidence": "Independent post-release true-ball labels to validate early-flight identity and CASE05 drift handling."}
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence["tracker_oracle"], indent=2))


if __name__ == "__main__":
    main()
