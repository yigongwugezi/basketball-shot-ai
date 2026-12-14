#!/usr/bin/env python3
"""Freeze the exact Recovery V3 candidate without committing or running fresh data."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_pre_release_identity_rescue import PreReleaseRescueConfig

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
V2 = DATA / "P_EYE_RECOVERY_V2"
V3 = DATA / "P_EYE_RECOVERY_V3"
V4 = DATA / "P_EYE_RECOVERY_V4"
TAP_SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")

FILES = [
    ROOT / "backend" / "p_eye_pre_release_identity_rescue.py",
    ROOT / "backend" / "p_eye_state_aware_fusion.py",
    ROOT / "scripts" / "run_p_eye_recovery_sprint_v1.py",
    ROOT / "scripts" / "run_p_eye_recovery_v2_tapnext_ablation.py",
    ROOT / "scripts" / "run_p_eye_recovery_v3_gap_aware_tapnext_ablation.py",
    ROOT / "scripts" / "run_p_eye_recovery_v3_regressions.py",
    TAP_SOURCE / "tapnet" / "tapnextpp" / "votsp2026" / "model.py",
    V3 / "GAP_AWARE_TAPNEXT_ABLATION_V2.json",
    V3 / "GAP_AWARE_TAPNEXT_TEST06_TEST07_REGRESSION_V1.json",
]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    missing = [str(path) for path in FILES if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)

    ablation = load(V3 / "GAP_AWARE_TAPNEXT_ABLATION_V2.json")
    regressions = load(V3 / "GAP_AWARE_TAPNEXT_TEST06_TEST07_REGRESSION_V1.json")
    rejected = load(V4 / "TRACKER_GUIDED_ROI_REDETECTION_V1.json")
    provenance = load(V2 / "P_EYE_RECOVERY_V2_IDENTITY_EVIDENCE.json")["tracker_oracle"]
    metrics = ablation["aggregates"]
    assert metrics["identity"] == "25/25"
    assert metrics["release_within_2"] == "20/25"
    assert metrics["false_trustedflight_05_07_08"] == "0/3"
    assert metrics["control_changes"] == 0
    assert regressions["acceptance"]["passed"] is True
    assert rejected["decision"]["production_integration"] == "REJECT_V1"

    raw_root = Path(r"local/data/raw")
    bilibili = list((raw_root / "bilibili").rglob("*.mp4"))
    confirmed = [path for path in (raw_root / "confirmed_videos").iterdir() if path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi"}]
    payload = {
        "schema_version": "P_EYE_RECOVERY_V3_CANDIDATE_FREEZE_V1",
        "candidate_id": "P_EYE_RECOVERY_V3_GAP_AWARE_TAPNEXT_V2",
        "status": "FROZEN_FOR_FRESH_EXAM",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_eligible": False,
        "git": {
            "a2_mainline_commit": "f0fce5f7404f0b469a665994cb44055fedd5729e",
            "current_head": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"),
            "candidate_phase_committed": False,
        },
        "method": {
            "anchor": "automatic existing strong multi-eye hand-supported candidate",
            "tapnext_role": "additive correspondence for existing detector candidates only",
            "candidate_match_radius_anchor_diameters": 1.5,
            "tracker_only_gap": "AMBIGUOUS with zero direct-ball confidence",
            "gap_scale": "offline interpolation from bracketing direct detector candidates",
            "visibility": "terminate at first not-visible; no tracker-only reacquisition",
            "prior_direct_x2_3": "preserve unchanged",
            "static_conflict": "negative evidence only",
            "trustedflight": "A2 final authority",
            "pre_release_config": dataclasses.asdict(PreReleaseRescueConfig()),
        },
        "runtime": {
            "python": "py -3.10",
            "device": "cpu",
            "import_order": "torch before sklearn",
        },
        "tapnextpp": {"checkpoint": provenance["checkpoint"], "source": provenance["source"]},
        "burned_development_results": {
            "metric_caveat": ablation["metric_caveat"],
            "identity": metrics["identity"],
            "release_within_2": metrics["release_within_2"],
            "false_trustedflight_05_07_08": metrics["false_trustedflight_05_07_08"],
            "trustedflight_available": metrics["trustedflight_available"],
            "control_changes": metrics["control_changes"],
            "TEST06_repair_preserved": regressions["acceptance"]["TEST06_repair_preserved"],
            "TEST07_WITHHELD_OOV_preserved": regressions["acceptance"]["TEST07_WITHHELD_OOV_preserved"],
        },
        "rejected_challengers": {
            "tracker_guided_roi_redetection_v1": {
                "decision": rejected["decision"]["production_integration"],
                "combined_full_or_roi_hits": rejected["global_summary"]["combined_full_or_roi_hits"],
                "gap_frames": rejected["global_summary"]["gap_frames"],
            }
        },
        "files": [{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in FILES],
        "fresh_exam": {
            "status": "WAITING_FOR_NEW_SOURCE",
            "reason": "No accepted source-level unseen video is currently present locally.",
            "local_bilibili_video_count": len(bilibili),
            "local_bilibili_status": "burned by CLEAN25/TEST05-07 or same-source material",
            "local_confirmed_video_count": len(confirmed),
            "local_confirmed_status": "historically reviewed/labeled research material; not fresh",
            "required_source": "new source video not previously viewed, labeled, mined, trained on, or used for threshold/model selection",
            "sequential_protocol": "select one source, hash and freeze it, run once, seal predictions, then annotate GT",
            "acceptance": {
                "identity": ">=20/25",
                "release_within_2": ">=20/25",
                "false_trustedflight": "<=1/25",
                "TEST06": "prior repair preserved",
                "TEST07": "WITHHELD/OOV preserved",
            },
        },
    }
    destination = V3 / "P_EYE_RECOVERY_V3_CANDIDATE_FREEZE_V1.json"
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [
        "# P-EYE Recovery V3 candidate freeze", "",
        f"- Candidate: `{payload['candidate_id']}`",
        f"- Status: **{payload['status']}**",
        f"- A2 baseline: `{payload['git']['a2_mainline_commit']}`",
        "- Phase B/V3 candidate is hash-frozen but not committed.",
        "- Production eligible: **no**; fresh source-level validation is required.", "",
        "## Burned development evidence", "",
        f"- Release-window identity: {metrics['identity']}",
        f"- Release ±2: {metrics['release_within_2']}",
        f"- False TrustedFlight 05/07/08: {metrics['false_trustedflight_05_07_08']}",
        f"- TrustedFlight available: {metrics['trustedflight_available']}",
        "- TEST06: preserved; TEST07: WITHHELD/OOV preserved; controls changed: 0.", "",
        "## Fresh exam", "",
        "Status: **WAITING_FOR_NEW_SOURCE**. Existing local Bilibili sources are burned; confirmed videos are historical reviewed/labeled material. A new source-level unseen video is required. Predictions must be sealed before GT annotation.", "",
        "## Excluded challenger", "",
        "Tracker-guided ROI redetection V1 remains rejected (2/11 combined raw-or-ROI gap coverage) and is not part of this candidate.",
    ]
    (V3 / "P_EYE_RECOVERY_V3_CANDIDATE_FREEZE_V1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(destination), "status": payload["status"], "fresh_exam": payload["fresh_exam"]["status"]}))


if __name__ == "__main__":
    main()
