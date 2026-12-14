from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_ROOT = Path(r"local/data/benchmarks/P-EYE-01")


def run(args: list[str]) -> None:
    print("\n>", " ".join(args), flush=True)
    proc = subprocess.run(args, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    py = sys.executable

    run([py, "-m", "unittest", "discover", "-s", "tests", "-p", "test_p_eye_state_aware_fusion.py", "-v"])
    run([py, "-m", "unittest", "discover", "-s", "tests", "-p", "test_p_eye_trajectory_kinematic_identity.py", "-v"])

    rows = []
    for i in range(1, 5):
        bench = BENCH_ROOT / f"CANONICAL_EYE_TEST_{i:02d}"
        x3 = bench / "predictions" / "p_eye_x3_state_aware_offline_fusion_v0_7.json"
        out = bench / "predictions" / "p_eye_x4_trajectory_kinematic_identity_v0_7.json"
        review = bench / "predictions" / "p_eye_x4_v0_7_review.mp4"
        if not x3.is_file():
            raise FileNotFoundError(f"X3.7 result missing: {x3}")

        run([
            py,
            "scripts/run_p_eye_x4_trajectory_kinematic_identity.py",
            "--benchmark", str(bench),
            "--x3", str(x3),
            "--output", str(out),
        ])
        run([
            py,
            "scripts/render_p_eye_x4_review.py",
            "--result", str(out),
            "--x3", str(x3),
            "--output", str(review),
        ])

        d = load_json(out)
        summary = d.get("summary") or {}
        seed = d.get("seed_prior") or {}
        opt = d.get("optimization") or {}
        corr = d.get("correction_diagnostics") or {}
        track = d.get("track") or []
        changed_frames = [
            int(item["frame_index"])
            for item in track
            if str(item.get("selection_origin") or "").startswith("X4_TRAJECTORY_KINEMATIC")
        ]
        rows.append({
            "benchmark_id": d.get("benchmark_id"),
            "status": d.get("status"),
            "seed_support_frames": seed.get("support_frames"),
            "seed_eligible_frames": seed.get("eligible_frames"),
            "seed_quarantined_tail_frames": seed.get("quarantined_tail_frames"),
            "optimization_frames": [opt.get("start_frame"), opt.get("end_frame")],
            "changed_from_x3_frame_count": summary.get("changed_from_x3_frame_count"),
            "changed_frames": changed_frames,
            "accepted_correction_segment_count": summary.get("accepted_correction_segment_count"),
            "rejected_correction_segment_count": summary.get("rejected_correction_segment_count"),
            "baseline_kinematic_cost": opt.get("baseline_kinematic_cost"),
            "published_kinematic_cost": opt.get("published_kinematic_cost"),
            "published_kinematic_gain": opt.get("published_kinematic_gain"),
            "interpolated_frames": corr.get("interpolated_frames"),
            "kinematic_outlier_quarantine_frames": corr.get("kinematic_outlier_quarantine_frames"),
            "kinematic_outlier_quarantine_records": corr.get("kinematic_outlier_quarantine_records"),
            "bidirectional_candidate_rescue_frames": corr.get("bidirectional_candidate_rescue_frames"),
            "bidirectional_candidate_rescue_records": corr.get("bidirectional_candidate_rescue_records"),
            "bidirectional_candidate_rescue_reflow_frames": corr.get("bidirectional_candidate_rescue_reflow_frames"),
            "static_island_quarantine_frames": corr.get("static_island_quarantine_frames"),
            "static_island_quarantine_records": corr.get("static_island_quarantine_records"),
            "interaction_event_guard_frames": corr.get("interaction_event_guard_frames"),
            "interaction_event_pre_roll_frames": corr.get("interaction_event_pre_roll_frames"),
            "interaction_event_guard_records": corr.get("interaction_event_guard_records"),
            "static_lock_risk_frames": corr.get("static_lock_risk_frames"),
            "accepted_segments": corr.get("accepted_segments"),
            "rejected_segments": corr.get("rejected_segments"),
            "trusted_flight_x4_status": summary.get("trusted_flight_x4_status"),
            "trusted_flight_x4_frames": summary.get("trusted_flight_x4_frames"),
            "trusted_flight_x4_point_count": summary.get("trusted_flight_x4_point_count"),
            "result": str(out),
            "review": str(review),
        })

    summary_path = BENCH_ROOT / "X4_V0_7_CANONICAL_REGRESSION_SUMMARY.json"
    summary_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== X4 V0.7 CANONICAL REGRESSION COMPLETE ===")
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(summary_path)


if __name__ == "__main__":
    main()
