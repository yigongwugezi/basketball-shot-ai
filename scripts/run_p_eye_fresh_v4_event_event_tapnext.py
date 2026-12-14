#!/usr/bin/env python3
"""Burned-set event-conditioned TAPNext identity and long-trace ablation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import frozen_release_for_identity
from scripts.run_p_eye_fresh_v3_gap_aware_tapnext import track_from_anchor
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import build_identity, full_pool

EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
PRED = EXAM / "PREDICTIONS"
ANCHORS = EXAM / "V4_INTERACTION_ANCHOR" / "INTERACTION_ANCHORS_V2_DUAL_WRIST.json"
SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")
METHOD = "V4_EVENT_HAND_BALL_TAPNEXT"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="*", type=int, default=list(range(1, 26)))
    args = parser.parse_args()
    anchors = {int(row["case"]): row for row in load(ANCHORS)["cases"]}
    pending = [case for case in args.cases if anchors[case]["anchor"] is not None]
    model = None
    if pending:
        sys.path.insert(0, str(SOURCE))
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        model = TAPNextPP.from_checkpoint(CHECKPOINT, device="cpu", input_resolution=256)

    for case in args.cases:
        base = PRED / f"CASE_{case:02d}" / "A2_BASELINE"
        out = PRED / f"CASE_{case:02d}" / METHOD
        x1 = load(base / "FIRST_PASS_X1.json")
        x2 = load(base / "FIRST_PASS_X2_X2_2.json")
        a2_identity = load(base / "FIRST_PASS_X2_3_A2_IDENTITY.json")
        pools = full_pool(x1)
        record = anchors[case]
        if record["anchor"] is None:
            identity, release, trace, detail = a2_identity, x2, {}, []
            status = "WITHHELD_NO_CONSECUTIVE_DIRECT_EVENT_ANCHOR"
        else:
            raw = record["anchor"]
            candidate = next(item for item in pools[int(raw["frame"])] if item.observation_id == raw["candidate_id"])
            # The third tuple item is the pre-inference shot-miner event, not
            # the possibly mis-associated pose peak from X2.
            event_frame = int(record["evidence"]["event_frame"])
            anchor = (int(raw["frame"]), candidate, event_frame, float(raw["fps"]))
            trace = track_from_anchor(model, EXAM / "CASES" / f"FRESH25_V3_{case:02d}" / "frames", anchor, max(pools))
            identity, detail = build_identity(x1, x2, pools, anchor, trace)
            try:
                release, _ = frozen_release_for_identity(identity, x2)
                status = "EVENT_ANCHOR_TAPNEXT_APPLIED"
            except (KeyError, TypeError, ValueError) as error:
                release = x2.copy()
                release["summary"] = {**(release.get("summary") or {}), "strict_release_frame": None, "strict_release_status": "insufficient_data"}
                status = f"DECODER_WITHHELD_{type(error).__name__}"
        result = {
            "schema_version": "P_EYE_FRESH_V4_EVENT_TAPNEXT_V1",
            "case": case,
            "method": METHOD,
            "status": status,
            "anchor": record["anchor"],
            "strict_release_frame": (release.get("summary") or {}).get("strict_release_frame"),
            "a2_final_gate": tf_gate(identity, release),
            "direct_candidate_matches": sum(row.get("status") == "DIRECT_CANDIDATE_MATCH" for row in detail),
            "ambiguous_tracker_gaps": sum(row.get("status") == "AMBIGUOUS_TRACKER_GAP" for row in detail),
            "first_tracker_not_visible": next((row["frame"] for row in detail if row.get("status") == "OUT_OF_VIEW_OR_TRACKER_NOT_VISIBLE"), None),
            "selection_detail": detail,
        }
        save(out / "IDENTITY.json", identity)
        save(out / "RELEASE.json", release)
        save(out / "TAPNEXT_TRACE_FULL.json", {str(frame): row for frame, row in trace.items()})
        save(out / "RESULT.json", result)
        print(
            f"CASE {case:02d}: {status}; release={result['strict_release_frame']}; "
            f"gate={result['a2_final_gate']['status']}; direct={result['direct_candidate_matches']}; "
            f"gaps={result['ambiguous_tracker_gaps']}; first_invisible={result['first_tracker_not_visible']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
