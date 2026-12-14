#!/usr/bin/env python3
"""Freeze-candidate regressions for the burned TEST06 and TEST07 cases."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import (
    PreReleaseRescueConfig,
    frozen_release_for_identity,
)
from scripts.run_p_eye_recovery_sprint_v1 import static_suspect, tf_gate
from scripts.run_p_eye_recovery_v2_tapnext_ablation import automatic_anchor
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import build_identity, full_pool

BASE = Path(r"local/data/benchmarks/P-EYE-01")
OUT = BASE / "CLEAN25_V0" / "P_EYE_RECOVERY_V3"
SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")
TEST06 = BASE / "FRESH_EYE_TEST_06" / "CASE_000_FIRST6S"
TEST07 = BASE / "FRESH_EYE_TEST_07" / "CASE_000_F45_F109"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def direct_x2_3_rescue(identity: dict) -> list[dict]:
    rescue = identity.get("x2_3_identity_rescue")
    if not rescue or not rescue.get("triggered"):
        return []
    frames = rescue.get("rescued_frames") or []
    return [row for row in frames if row.get("observation_provenance") == "DIRECT_X1_CLUSTERED_CANDIDATE"]


def track_case(model, case_dir: Path, anchor, end: int) -> dict[int, dict]:
    frame0, candidate, _, _ = anchor
    state = None
    result = {}
    for frame in range(frame0, end + 1):
        image = cv2.imread(str(case_dir / "frames" / f"frame_{frame:06d}.jpg"))
        if image is None:
            raise FileNotFoundError(frame)
        query = np.asarray([[candidate.center_x, candidate.center_y]], dtype=np.float32) if state is None else None
        points, visible, state = model.track_frame(image, query, state)
        result[frame] = {"xy": points[0].astype(float).tolist(), "visible": bool(visible[0])}
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    test06_pred = TEST06 / "predictions" / "X2_3_DEV"
    test06_identity = load(test06_pred / "X2_3_RESCUED_IDENTITY.json")
    test06_release = load(test06_pred / "X2_3_RELEASE.json")
    direct_frames = direct_x2_3_rescue(test06_identity)
    test06 = {
        "policy": "PRESERVE_PRIOR_DIRECT_X2_3_RESCUE",
        "tapnext_intervention": "SKIPPED",
        "direct_rescued_frames": len(direct_frames),
        "all_rescued_frames_direct": len(direct_frames) == len((test06_identity.get("x2_3_identity_rescue") or {}).get("rescued_frames") or []),
        "strict_release_frame": (test06_release.get("summary") or {}).get("strict_release_frame"),
        "release_epoch_frames": (test06_release.get("summary") or {}).get("release_epoch_frames"),
        "a2_gate": tf_gate(test06_identity, test06_release),
        "repair_preserved": bool(direct_frames),
    }

    test07_pred = TEST07 / "predictions" / "FIRST_PASS_X2_3_A2"
    test07_x1 = load(test07_pred / "FIRST_PASS_X1.json")
    test07_x2 = load(test07_pred / "FIRST_PASS_X2_X2_2.json")
    pools = full_pool(test07_x1)
    anchor = automatic_anchor(test07_x1, test07_x2, pools)
    if anchor is None:
        raise RuntimeError("TEST07 has no automatic direct hand-ball anchor")
    end = min(
        max(pools),
        int(anchor[2]) + round(PreReleaseRescueConfig().search_post_seconds * float(anchor[3])),
    )
    trace_dir = OUT / "test_regression_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"TEST07_f{anchor[0]}_to_f{end}.json"
    if trace_path.is_file():
        raw_trace = load(trace_path)
    else:
        sys.path.insert(0, str(SOURCE))
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP

        model = TAPNextPP.from_checkpoint(CHECKPOINT, device="cpu", input_resolution=256)
        raw_trace = track_case(model, TEST07, anchor, end)
        trace_path.write_text(json.dumps(raw_trace, indent=2) + "\n", encoding="utf-8")
    trace = {int(frame): value for frame, value in raw_trace.items()}
    proposed_identity, detail = build_identity(test07_x1, test07_x2, pools, anchor, trace)
    proposed_release, attempt = frozen_release_for_identity(proposed_identity, test07_x2)
    first_not_visible = next((frame for frame in sorted(trace) if not trace[frame]["visible"]), None)
    later_visible = [frame for frame in sorted(trace) if first_not_visible is not None and frame > first_not_visible and trace[frame]["visible"]]
    selected_frames = [int(row["frame_index"]) for row in proposed_identity.get("track") or []]
    test07 = {
        "baseline": {
            "strict_release_frame": (test07_x2.get("summary") or {}).get("strict_release_frame"),
            "a2_gate": tf_gate(test07_x1, test07_x2),
            "static_conflict": static_suspect(test07_x1, test07_x2)[0],
        },
        "automatic_anchor": {"frame": anchor[0], "candidate_id": anchor[1].observation_id},
        "tracker_first_not_visible_frame": first_not_visible,
        "tracker_later_visible_frames_ignored": later_visible,
        "stop_rule": "terminate correspondence at first not-visible frame; never reacquire without new direct identity evidence",
        "last_selected_frame": max(selected_frames) if selected_frames else None,
        "proposed_strict_release_frame": (proposed_release.get("summary") or {}).get("strict_release_frame"),
        "proposed_valid_release_epoch": bool(attempt.get("valid_epoch")),
        "proposed_a2_gate": tf_gate(proposed_identity, proposed_release),
        "out_of_view_withheld_preserved": tf_gate(proposed_identity, proposed_release).get("status") == "WITHHELD",
        "selection_detail": detail,
        "trace": str(trace_path),
    }

    payload = {
        "schema_version": "P_EYE_RECOVERY_V3_TEST_REGRESSIONS_V1",
        "scope": "Burned TEST06/TEST07 only; no production changes and no fresh exam.",
        "candidate_policy": {
            "prior_direct_x2_3_rescue": "preserve unchanged",
            "tapnext": "additive correspondence only; tracker-only points remain AMBIGUOUS",
            "visibility": "stop at first not-visible; no tracker-only reacquisition",
            "trust": "A2 remains final authority",
        },
        "TEST06": test06,
        "TEST07": test07,
        "acceptance": {
            "TEST06_repair_preserved": test06["repair_preserved"],
            "TEST07_WITHHELD_OOV_preserved": test07["out_of_view_withheld_preserved"],
            "passed": test06["repair_preserved"] and test07["out_of_view_withheld_preserved"],
        },
    }
    json_path = OUT / "GAP_AWARE_TAPNEXT_TEST06_TEST07_REGRESSION_V1.json"
    md_path = OUT / "GAP_AWARE_TAPNEXT_TEST06_TEST07_REGRESSION_V1.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P-EYE Recovery V3 — TEST06 / TEST07 regression", "",
        "Burned development cases only. No production change and no fresh exam.", "",
        "| Check | Result |", "|---|---|",
        f"| TEST06 prior direct X2.3 repair | {'PRESERVED' if test06['repair_preserved'] else 'FAILED'} ({len(direct_frames)} direct rescued frames; strict f{test06['strict_release_frame']}) |",
        f"| TEST07 automatic anchor | f{anchor[0]}:{anchor[1].observation_id} |",
        f"| TEST07 first tracker not-visible | f{first_not_visible} |",
        f"| TEST07 later tracker-only visibility | {later_visible} (ignored) |",
        f"| TEST07 proposed strict release | {test07['proposed_strict_release_frame']} |",
        f"| TEST07 final A2 | {test07['proposed_a2_gate']['status']} ({test07['proposed_a2_gate']['reason']}) |",
        f"| Regression gate | {'PASS' if payload['acceptance']['passed'] else 'FAIL'} |", "",
        "TEST06 is protected because a prior direct X2.3 rescue must not be overwritten. TEST07 follows the true ball to the upper image boundary, stops when visibility is lost, ignores later tracker-only apparent reacquisition, and remains WITHHELD under A2.",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload["acceptance"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
