#!/usr/bin/env python3
"""Conservative arbitration between frozen A2 and experimental recovery.

Recovery is additive: a failed recovery path may not veto an already qualified
A2 identity when that baseline independently survives the existing semantic
goal/lifecycle checks.  No A2 or lifecycle thresholds are changed here.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch  # Keep the known Windows DLL import order.

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_p_eye_recovery_sprint_v1 import tf_gate
from scripts.run_p_eye_v6_goal_reanchor_ablation import flight_intent


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def preserve_baseline(*, v6_status: str, a2_status: str, gate: dict, intent: dict) -> bool:
    """Require three independent qualifications before recovery can defer to A2."""
    return bool(
        v6_status != "V6_APPLIED"
        and a2_status == "AVAILABLE"
        and gate.get("status") == "AVAILABLE"
        and intent.get("status") == "SUPPORTED"
    )


def direct_goal_contact(identity: dict, release: int, hoop_xyxy: list[float]) -> int | None:
    """Return direct post-release ball/goal box contact without a distance threshold."""
    hx1, hy1, hx2, hy2 = map(float, hoop_xyxy)
    for row in sorted(identity.get("track") or [], key=lambda item: int(item["frame_index"])):
        if int(row["frame_index"]) <= release or row.get("observation_type") in {"AMBIGUOUS", "INTERPOLATED"}:
            continue
        box = row.get("bbox_xyxy")
        if not box:
            continue
        x1, y1, x2, y2 = map(float, box)
        if max(x1, hx1) <= min(x2, hx2) and max(y1, hy1) <= min(y2, hy2):
            return int(row["frame_index"])
    return None


def _boxes_overlap(a: list[float], b: list[float]) -> bool:
    return max(a[0], b[0]) <= min(a[2], b[2]) and max(a[1], b[1]) <= min(a[3], b[3])


def semantic_rim_box(hoop_payload: dict) -> list[float] | None:
    """Recover the rim part jointly attached to both selected hoop and backboard."""
    rims = []
    for sample in hoop_payload.get("samples") or []:
        selected = sample.get("selected")
        proposals = sample.get("top_proposals") or []
        backboards = sorted(
            (row for row in proposals if row.get("query") == "a basketball backboard"),
            key=lambda row: float(row.get("confidence") or 0.0),
            reverse=True,
        )
        if selected is None or not backboards:
            continue
        compatible = [
            row for row in proposals
            if row.get("query") == "a basketball rim"
            and _boxes_overlap(row["xyxy"], selected["xyxy"])
            and _boxes_overlap(row["xyxy"], backboards[0]["xyxy"])
        ]
        if compatible:
            rims.append(max(compatible, key=lambda row: float(row.get("confidence") or 0.0)))
    if len(rims) < 2:
        return None
    return [statistics.median(row["xyxy"][axis] for row in rims) for axis in range(4)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--v6-eval-dir", default="V6_GOAL_STRUCTURE_ABLATION")
    parser.add_argument("--hoop-eval-dir", default="V5_OWLV2_HOOP_STRUCTURE_ABLATION")
    parser.add_argument("--output-eval-dir", default="V7_CONSERVATIVE_ARBITRATION_ABLATION")
    parser.add_argument("--aggregate-stem", default="V7_CONSERVATIVE_ARBITRATION_ABLATION_V1")
    args = parser.parse_args()

    rows = []
    for case in sorted(path for path in args.benchmark.iterdir() if (path / "eval" / args.v6_eval_dir / "RESULT.json").is_file()):
        eval_root = case / "eval"
        v5 = load(eval_root / "V5_CROSS_SOURCE" / "RESULT.json")
        v6_root = eval_root / args.v6_eval_dir
        v6 = load(v6_root / "RESULT.json")
        v6_identity = load(v6_root / "IDENTITY.json")
        v6_release = load(v6_root / "RELEASE.json")
        hoop_payload = load(eval_root / args.hoop_eval_dir / "HOOP.json")
        hoop = hoop_payload.get("hoop_xyxy")
        rim = semantic_rim_box(hoop_payload)

        baseline_root = eval_root / "A2_BASELINE"
        baseline_identity = load(baseline_root / "FIRST_PASS_X2_3_A2_IDENTITY.json")
        baseline_release = load(baseline_root / "FIRST_PASS_X2_X2_2.json")
        strict = (baseline_release.get("summary") or {}).get("strict_release_frame")
        baseline_gate = tf_gate(baseline_identity, baseline_release)
        baseline_intent = {"status": "WITHHELD", "reason": "missing_release_or_goal"}
        qualified_identity = baseline_identity
        if strict is not None and hoop is not None and baseline_identity.get("track"):
            baseline_intent = flight_intent(baseline_identity, int(strict), hoop)
            contact_frame = direct_goal_contact(baseline_identity, int(strict), rim) if rim is not None else None
            if contact_frame is not None:
                baseline_intent = {
                    **baseline_intent,
                    "status": "SUPPORTED",
                    "reason": "direct_post_release_ball_semantic_rim_contact",
                    "direct_goal_contact_frame": contact_frame,
                    "semantic_rim_xyxy": rim,
                }

        use_baseline = preserve_baseline(
            v6_status=str(v6.get("status")),
            a2_status=str(v5.get("a2_baseline_status")),
            gate=baseline_gate,
            intent=baseline_intent,
        )
        if use_baseline:
            identity, release = qualified_identity, baseline_release
            status = "V7_BASELINE_PRESERVED"
            reason = "qualified_a2_baseline_survives_independent_goal_lifecycle_evidence"
        else:
            identity, release = v6_identity, v6_release
            status = str(v6.get("status"))
            reason = "v6_preserved_or_baseline_not_independently_qualified"

        out = eval_root / args.output_eval_dir
        save(out / "IDENTITY.json", identity)
        save(out / "RELEASE.json", release)
        result = {
            "benchmark": case.name,
            "status": status,
            "selection": "A2_BASELINE" if use_baseline else "V6_RECOVERY",
            "reason": reason,
            "v6_status": v6.get("status"),
            "a2_baseline_status": v5.get("a2_baseline_status"),
            "strict_release_frame": (release.get("summary") or {}).get("strict_release_frame"),
            "a2_final_gate": tf_gate(identity, release),
            "baseline_goal_lifecycle": baseline_intent,
            "track_frames": len(identity.get("track") or []),
            "ground_truth_read": False,
            "production_eligible": False,
        }
        save(out / "RESULT.json", result)
        rows.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)

    save(args.benchmark.parent / f"{args.aggregate_stem}.json", {
        "schema_version": "P_EYE_V7_CONSERVATIVE_ARBITRATION_ABLATION_V1",
        "scope": "burned development only",
        "principle": "failed additive recovery cannot veto a qualified A2 baseline without independent negative evidence",
        "new_thresholds": False,
        "a2_mainline_changed": False,
        "ground_truth_read": False,
        "production_eligible": False,
        "cases": rows,
    })


if __name__ == "__main__":
    main()
