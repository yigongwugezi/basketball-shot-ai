#!/usr/bin/env python3
"""Run the hash-frozen Recovery V3 candidate on the sealed fresh 25.

No ground truth is read. TAPNext++ is used only to add correspondence to
existing detector candidates; tracker-only gaps remain AMBIGUOUS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    PreReleaseRescueConfig,
    build_candidates,
    frozen_release_for_identity,
)
from backend.p_eye_state_aware_fusion import StateAwareFusionConfig
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
from scripts.run_p_eye_recovery_v2_tapnext_ablation import automatic_anchor
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import build_identity

EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
PREDICTIONS = EXAM / "PREDICTIONS"
FREEZE = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0/P_EYE_RECOVERY_V3/P_EYE_RECOVERY_V3_CANDIDATE_FREEZE_V1.json")
SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")
METHOD = "P_EYE_RECOVERY_V3_GAP_AWARE_TAPNEXT_V2"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_candidate() -> dict:
    frozen = load(FREEZE)
    if frozen["candidate_id"] != METHOD:
        raise RuntimeError("Unexpected frozen candidate identifier")
    mismatches = []
    for item in frozen["files"]:
        path = Path(item["path"])
        if not path.is_file() or sha256(path) != item["sha256"]:
            mismatches.append(str(path))
    if mismatches:
        raise RuntimeError(f"Frozen candidate hash mismatch: {mismatches}")
    return frozen


def full_pool(x1: dict) -> dict:
    return build_candidates(x1, StateAwareFusionConfig(max_candidates_per_frame=10_000))


def track_from_anchor(model, frames: Path, anchor, end: int) -> dict[int, dict]:
    frame0, candidate, _, _ = anchor
    state = None
    result = {}
    for frame in range(frame0, end + 1):
        image = cv2.imread(str(frames / f"frame_{frame:06d}.jpg"))
        if image is None:
            raise FileNotFoundError(frames / f"frame_{frame:06d}.jpg")
        query = np.asarray([[candidate.center_x, candidate.center_y]], dtype=np.float32) if state is None else None
        points, visible, state = model.track_frame(image, query, state)
        result[frame] = {"xy": points[0].astype(float).tolist(), "visible": bool(visible[0])}
    return result


def baseline_record(identity: dict, release: dict) -> dict:
    summary = release.get("summary") or {}
    return {
        "strict_release_frame": summary.get("strict_release_frame"),
        "a2_gate": tf_gate(identity, release),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="*", type=int, default=list(range(1, 26)))
    args = parser.parse_args()
    frozen = verify_frozen_candidate()
    fresh = load(EXAM / "FROZEN_FRESH25.json")
    if fresh["candidate_under_test"] != METHOD:
        raise RuntimeError("Fresh protocol names a different candidate")

    sys.path.insert(0, str(SOURCE))
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP

    pending = [case for case in args.cases if not (PREDICTIONS / f"CASE_{case:02d}" / "V3_GAP_AWARE_TAPNEXT" / "RESULT.json").is_file()]
    model = TAPNextPP.from_checkpoint(CHECKPOINT, device="cpu", input_resolution=256) if pending else None
    for case in args.cases:
        case_root = EXAM / "CASES" / f"FRESH25_V3_{case:02d}"
        a2_root = PREDICTIONS / f"CASE_{case:02d}" / "A2_BASELINE"
        out = PREDICTIONS / f"CASE_{case:02d}" / "V3_GAP_AWARE_TAPNEXT"
        result_path = out / "RESULT.json"
        if result_path.is_file():
            print(f"CASE {case:02d}: cached")
            continue
        x1 = load(a2_root / "FIRST_PASS_X1.json")
        a2_identity = load(a2_root / "FIRST_PASS_X2_3_A2_IDENTITY.json")
        x2 = load(a2_root / "FIRST_PASS_X2_X2_2.json")
        pools = full_pool(x1)
        try:
            anchor = automatic_anchor(x1, x2, pools)
        except (TypeError, ValueError):
            anchor = None
        baseline = baseline_record(a2_identity, x2)
        if anchor is None:
            identity, release = a2_identity, x2
            detail = []
            status = "PRESERVED_A2_NO_STRONG_DIRECT_ANCHOR"
            trace = {}
            anchor_record = None
            attempt = None
        else:
            end = min(max(pools), int(anchor[2]) + round(PreReleaseRescueConfig().search_post_seconds * float(anchor[3])))
            trace = track_from_anchor(model, case_root / "frames", anchor, end)
            identity, detail = build_identity(x1, x2, pools, anchor, trace)
            anchor_record = {
                "frame": int(anchor[0]),
                "candidate_id": anchor[1].observation_id,
                "xy": [float(anchor[1].center_x), float(anchor[1].center_y)],
            }
            try:
                release, attempt = frozen_release_for_identity(identity, x2)
                status = "V3_APPLIED"
            except (KeyError, TypeError, ValueError) as error:
                release = x2.copy()
                release["summary"] = {**(release.get("summary") or {}), "strict_release_frame": None, "strict_release_status": "insufficient_data"}
                attempt = {"error": f"{type(error).__name__}: {error}"}
                status = "V3_DECODER_WITHHELD"

        save(out / "IDENTITY.json", identity)
        save(out / "RELEASE.json", release)
        save(out / "TAPNEXT_TRACE.json", {str(frame): item for frame, item in trace.items()})
        final_gate = tf_gate(identity, release)
        result = {
            "schema_version": "P_EYE_FRESH_V3_RESULT_V1",
            "case": case,
            "candidate_id": METHOD,
            "ground_truth_read": False,
            "status": status,
            "anchor": anchor_record,
            "baseline": baseline,
            "v3": {
                "strict_release_frame": (release.get("summary") or {}).get("strict_release_frame"),
                "a2_gate": final_gate,
                "attempt_valid_epoch": None if attempt is None else attempt.get("valid_epoch"),
                "ambiguous_gap_frames": [row["frame"] for row in detail if row["status"] == "AMBIGUOUS_TRACKER_GAP"],
                "first_not_visible_frame": next((row["frame"] for row in detail if row["status"] == "OUT_OF_VIEW_OR_TRACKER_NOT_VISIBLE"), None),
            },
            "selection_detail": detail,
        }
        save(result_path, result)
        print(f"CASE {case:02d}: {status}, anchor={anchor_record}, strict={result['v3']['strict_release_frame']}, gate={final_gate['status']}", flush=True)

    all_results = [PREDICTIONS / f"CASE_{case:02d}" / "V3_GAP_AWARE_TAPNEXT" / "RESULT.json" for case in range(1, 26)]
    if not all(path.is_file() for path in all_results):
        print("Partial run complete; prediction seal not written.")
        return
    outputs = []
    for case in range(1, 26):
        directory = PREDICTIONS / f"CASE_{case:02d}" / "V3_GAP_AWARE_TAPNEXT"
        for name in ("IDENTITY.json", "RELEASE.json", "TAPNEXT_TRACE.json", "RESULT.json"):
            path = directory / name
            outputs.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
    rows = [load(path) for path in all_results]
    seal = {
        "schema_version": "P_EYE_FRESH_V3_PREDICTION_SEAL_V1",
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_id": METHOD,
        "ground_truth_read": False,
        "application_rule_frozen_before_scoring": "Apply only when automatic strong multi-eye hand-supported anchor exists; otherwise preserve A2 unchanged.",
        "tracker_role": "Additive correspondence to existing detector candidates only; tracker-only gaps are AMBIGUOUS.",
        "fresh_manifest_sha256": sha256(EXAM / "FROZEN_FRESH25.json"),
        "candidate_freeze_sha256": sha256(FREEZE),
        "checkpoint": {"path": str(CHECKPOINT), "bytes": CHECKPOINT.stat().st_size, "sha256": sha256(CHECKPOINT)},
        "frozen_candidate_files": frozen["files"],
        "summary_without_gt": {
            "v3_applied": sum(row["status"].startswith("V3_") for row in rows),
            "a2_preserved_no_anchor": sum(row["status"].startswith("PRESERVED_A2") for row in rows),
            "strict_release_available": sum(row["v3"]["strict_release_frame"] is not None for row in rows),
            "trustedflight_available": sum(row["v3"]["a2_gate"]["status"] == "AVAILABLE" for row in rows),
        },
        "outputs": outputs,
    }
    save(EXAM / "V3_PREDICTION_SEAL.json", seal)
    print(json.dumps(seal["summary_without_gt"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
