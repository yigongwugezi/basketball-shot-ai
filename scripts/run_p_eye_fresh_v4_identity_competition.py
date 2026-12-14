#!/usr/bin/env python3
"""Burned fresh-source ablation for current-shot identity competition.

Other basketballs remain valid detector candidates.  This ablation only
changes which candidate path represents the ball involved in the current
shooting-hand interaction.  Frozen A2 artifacts are read-only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_p_eye_recovery_sprint_v1 import a1_identity, tf_gate

EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
PRED = EXAM / "PREDICTIONS"
METHOD = "V4_CURRENT_SHOT_IDENTITY_A1_A2"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="*", type=int, default=list(range(1, 26)))
    args = parser.parse_args()
    summary = []
    for case in args.cases:
        base = PRED / f"CASE_{case:02d}" / "A2_BASELINE"
        out = PRED / f"CASE_{case:02d}" / METHOD
        x1 = load(base / "FIRST_PASS_X1.json")
        x2 = load(base / "FIRST_PASS_X2_X2_2.json")
        a2_identity = load(base / "FIRST_PASS_X2_3_A2_IDENTITY.json")

        replacement, evidence = a1_identity(x1, x2)
        if replacement is None:
            identity = a2_identity
            release = x2
            status = "PRESERVED_A2"
        else:
            identity = replacement
            release = evidence["release"]
            status = "CURRENT_SHOT_IDENTITY_RESELECTED"

        compact_evidence = {key: value for key, value in evidence.items() if key != "release"}
        result = {
            "schema_version": "P_EYE_FRESH_V4_CURRENT_SHOT_IDENTITY_V1",
            "case": case,
            "method": METHOD,
            "scope": "burned diagnostic set; no frozen A2 files modified",
            "status": status,
            "identity_rule": "retain all basketball candidates; select the path supported by multi-frame shooting-hand interaction and penalize a hand-detached static image locus",
            "a1_evidence": compact_evidence,
            "strict_release_frame": (release.get("summary") or {}).get("strict_release_frame"),
            "a2_final_gate": tf_gate(identity, release),
            "changed_frames": len((identity.get("x2_3_identity_rescue") or {}).get("rescued_frames") or []),
        }
        save(out / "IDENTITY.json", identity)
        save(out / "RELEASE.json", release)
        save(out / "RESULT.json", result)
        summary.append(result)
        print(
            f"CASE {case:02d}: {status}; changed={result['changed_frames']}; "
            f"release={result['strict_release_frame']}; gate={result['a2_final_gate']['status']}",
            flush=True,
        )

    save(EXAM / "P_EYE_FRESH_V4_CURRENT_SHOT_IDENTITY_V1.json", {
        "schema_version": "P_EYE_FRESH_V4_CURRENT_SHOT_IDENTITY_SUMMARY_V1",
        "method": METHOD,
        "scope": "burned diagnostic set",
        "cases": summary,
        "aggregate_without_identity_gt": {
            "reselected_cases": [row["case"] for row in summary if row["status"] == "CURRENT_SHOT_IDENTITY_RESELECTED"],
            "trustedflight_available": sum(row["a2_final_gate"]["status"] == "AVAILABLE" for row in summary),
            "strict_release_available": sum(row["strict_release_frame"] is not None for row in summary),
        },
    })


if __name__ == "__main__":
    main()
