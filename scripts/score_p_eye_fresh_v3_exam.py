#!/usr/bin/env python3
"""Score sealed Fresh V3 predictions from post-seal visual review."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
PRED = ROOT / "PREDICTIONS"
IDENTITY_A2: set[int] = set()
IDENTITY_V3 = {5, 8, 11, 12, 16, 19, 20, 22, 25}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def release_ok(frame, gt) -> bool:
    return frame is not None and gt is not None and abs(int(frame) - int(gt)) <= 2


def main() -> None:
    seal_path = ROOT / "V3_PREDICTION_SEAL.json"
    seal = load(seal_path)
    mismatches = [item["path"] for item in seal["outputs"] if sha256(Path(item["path"])) != item["sha256"]]
    if mismatches:
        raise RuntimeError(f"Prediction seal mismatch: {mismatches}")
    gt = load(ROOT / "FRESH_V3_RELEASE_GT_V1.json")
    rows = []
    for label in gt["cases"]:
        case = int(label["case"])
        result = load(PRED / f"CASE_{case:02d}" / "V3_GAP_AWARE_TAPNEXT" / "RESULT.json")
        base_frame = result["baseline"]["strict_release_frame"]
        v3_frame = result["v3"]["strict_release_frame"]
        base_gate = result["baseline"]["a2_gate"]["status"]
        v3_gate = result["v3"]["a2_gate"]["status"]
        eligible = bool(label["eligible"])
        gt_frame = label["release_frame"]
        a2_identity = eligible and case in IDENTITY_A2
        v3_identity = eligible and case in IDENTITY_V3
        a2_false_tf = base_gate == "AVAILABLE" and (not a2_identity or (gt_frame is not None and base_frame < gt_frame - 2))
        v3_false_tf = v3_gate == "AVAILABLE" and (not v3_identity or (gt_frame is not None and v3_frame < gt_frame - 2))
        rows.append({
            "case": case,
            "eligible": eligible,
            "ineligible_reason": label.get("reason"),
            "release_gt": gt_frame,
            "a2": {"identity": a2_identity, "strict_release": base_frame, "release_within_2": release_ok(base_frame, gt_frame), "trustedflight": base_gate, "false_trustedflight": a2_false_tf},
            "v3": {"identity": v3_identity, "strict_release": v3_frame, "release_within_2": release_ok(v3_frame, gt_frame), "trustedflight": v3_gate, "false_trustedflight": v3_false_tf},
            "v3_application": result["status"],
        })

    def metrics(name: str) -> dict:
        available = sum(row[name]["trustedflight"] == "AVAILABLE" for row in rows)
        return {
            "identity": f"{sum(row[name]['identity'] for row in rows)}/25",
            "identity_eligible_only": f"{sum(row[name]['identity'] for row in rows)}/22",
            "release_within_2": f"{sum(row[name]['release_within_2'] for row in rows)}/25",
            "release_within_2_eligible_only": f"{sum(row[name]['release_within_2'] for row in rows)}/22",
            "false_trustedflight": f"{sum(row[name]['false_trustedflight'] for row in rows)}/25",
            "trustedflight_available": f"{available}/25",
            "withheld": f"{25 - available}/25",
        }

    payload = {
        "schema_version": "P_EYE_FRESH_V3_EXAM_SCORE_V1",
        "status": "DIAGNOSTIC_ONLY_PROTOCOL_ELIGIBILITY_FAILURE",
        "candidate": seal["candidate_id"],
        "prediction_seal_sha256": sha256(seal_path),
        "ground_truth": str(ROOT / "FRESH_V3_RELEASE_GT_V1.json"),
        "identity_definition": "Human visual agreement with the physical ball on every judgeable frame from release through release+5; conservative failure on drift or repeated background locus.",
        "ineligible_frozen_cases": [row["case"] for row in rows if not row["eligible"]],
        "metrics": {"A2_BASELINE": metrics("a2"), "V3_GAP_AWARE_TAPNEXT": metrics("v3")},
        "acceptance": {
            "identity_at_least_20": sum(row["v3"]["identity"] for row in rows) >= 20,
            "release_within_2_at_least_20": sum(row["v3"]["release_within_2"] for row in rows) >= 20,
            "false_trustedflight_at_most_1": sum(row["v3"]["false_trustedflight"] for row in rows) <= 1,
            "fresh_exam_valid": False,
            "freeze_candidate_for_production": False,
        },
        "cases": rows,
    }
    output = ROOT / "P_EYE_FRESH_V3_EXAM_SCORE_V1.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P-EYE Fresh V3 diagnostic score", "",
        "This exam is diagnostic only: frozen cases 01, 09, and 14 violate the predeclared clip-eligibility rule and were retained rather than replaced.", "",
        "| Metric | A2 baseline | V3 gap-aware TAPNext |", "|---|---:|---:|",
    ]
    for key in ("identity", "release_within_2", "false_trustedflight", "trustedflight_available", "withheld"):
        lines.append(f"| {key} | {payload['metrics']['A2_BASELINE'][key]} | {payload['metrics']['V3_GAP_AWARE_TAPNEXT'][key]} |")
    lines.extend(["", "| Case | Eligible | GT release | A2 id / rel / TF | V3 id / rel / TF | V3 application |", "|---:|---|---:|---|---|---|"])
    for row in rows:
        lines.append(f"| {row['case']:02d} | {row['eligible']} | {row['release_gt']} | {row['a2']['identity']} / {row['a2']['strict_release']} / {row['a2']['trustedflight']} | {row['v3']['identity']} / {row['v3']['strict_release']} / {row['v3']['trustedflight']} | {row['v3_application']} |")
    (ROOT / "P_EYE_FRESH_V3_EXAM_SCORE_V1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
