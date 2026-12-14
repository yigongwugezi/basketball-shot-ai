#!/usr/bin/env python3
"""Freeze the prediction-blind 25-shot V3 prospective exam."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
MINING = EXAM / "MINING" / "FRESH_V3_S01"
IDS = """C002 C006 C011 C018 C023 C029 C035 C041 C048 C053 C061 C068 C073
C078 C084 C090 C097 C102 C106 C111 C115 C122 C128 C134 C143""".split()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    target = EXAM / "FROZEN_FRESH25.json"
    if target.exists():
        raise FileExistsError(target)
    proposals = json.loads((MINING / "candidates.json").read_text(encoding="utf-8"))
    by_id = {row["candidate_id"]: row for row in proposals["candidates"]}
    cases = []
    for number, suffix in enumerate(IDS, 1):
        candidate_id = f"FRESH_V3_S01_{suffix}"
        row = by_id[candidate_id]
        clip = Path(row["clip_path"])
        case_id = f"FRESH25_V3_{number:02d}"
        case_dir = EXAM / "CASES" / case_id
        subprocess.run([
            sys.executable, str(ROOT / "scripts" / "prepare_p_eye_benchmark.py"),
            "--benchmark", str(case_dir), "--source-video", str(clip),
            "--benchmark-id", case_id, "--source-unit", "BV1854y1U7N1_P01",
        ], cwd=ROOT, check=True)
        cases.append({
            "case": number, "case_id": case_id, "candidate_id": candidate_id,
            "proposal_peak_time": row["proposal_peak_time"],
            "parent_clip_start_time": row["clip_start_time"],
            "parent_clip_end_time": row["clip_end_time"],
            "clip_path": str(clip), "clip_sha256": digest(clip),
        })
    assert len(cases) == 25 and len({row["clip_sha256"] for row in cases}) == 25
    payload = {
        "schema_version": "P_EYE_FRESH25_V3_V1",
        "status": "FROZEN_BEFORE_ANY_P_EYE_INFERENCE",
        "candidate_under_test": "P_EYE_RECOVERY_V3_GAP_AWARE_TAPNEXT_V2",
        "source_unit": "BV1854y1U7N1_P01",
        "source_sha256": "05394B1CA2684EEAEA6355B938CC412A83533547B1EDB338B2D83E2A2F6EA793",
        "selection": "prediction-blind human eligibility review, then systematic temporal quantiles",
        "review_material": "raw RGB only; no P-EYE output",
        "case_count": 25,
        "cases": cases,
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"frozen": len(cases), "path": str(target)}))


if __name__ == "__main__":
    main()
