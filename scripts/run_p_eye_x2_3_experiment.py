from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def appearance_map(x1: dict) -> dict[str, tuple[float, ...]]:
    from backend.basketball_eye_fusion import FusionConfig, build_candidate_pool, build_observation_frames

    paths = [Path(path) for path in x1.get("input_predictions") or []]
    if not paths or not all(path.is_file() for path in paths):
        return {}
    payloads = [load(path) for path in paths]
    frames = build_observation_frames(build_candidate_pool(payloads), FusionConfig())
    return {candidate.observation_id: candidate.appearance for candidates in frames.values() for candidate in candidates if candidate.appearance is not None}


def baseline_paths(benchmark: Path, test_number: int) -> tuple[Path, Path]:
    predictions = benchmark / "predictions"
    if test_number == 5:
        return predictions / "FIRST_PASS_X1.json", predictions / "FIRST_PASS_X2_X2_2.json"
    return predictions / "p_eye_x1_temporal_identity_fusion_v0_1.json", predictions / "p_eye_x2_human_ball_release_trusted_flight_v0_2.json"


def main() -> None:
    from backend.p_eye_pre_release_identity_rescue import evaluate_ablation

    parser = argparse.ArgumentParser()
    parser.add_argument("--test06", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    test06, output = args.test06.resolve(), args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing experiment directory: {output}")
    output.mkdir(parents=True)
    predictions = test06 / "predictions"
    x1_path, x2_path = predictions / "FIRST_PASS_X1.json", predictions / "FIRST_PASS_X2_X2_2.json"
    x1, x2 = load(x1_path), load(x2_path)
    appearances = appearance_map(x1)
    ablations = [{"ablation": "A0", "rescue_triggered": False, "changed_frames": 0, "strict_release_status": (x2.get("summary") or {}).get("strict_release_status"), "strict_release_frame": (x2.get("summary") or {}).get("strict_release_frame"), "release_epoch": (x2.get("summary") or {}).get("release_epoch_frames"), "trusted_flight_status": (x2.get("summary") or {}).get("trusted_flight_status"), "failure_reason": (x2.get("human_ball_release") or {}).get("strict_release", {}).get("reason"), "runtime_seconds": 0.0}]
    final_identity = final_release = None
    for name in ("A1", "A2", "A3"):
        started = time.perf_counter()
        summary, identity, release = evaluate_ablation(x1, x2, name, appearances)
        summary["runtime_seconds"] = round(time.perf_counter() - started, 6)
        ablations.append(summary)
        if name == "A3":
            final_identity, final_release = identity, release
    save(output / "X2_3_ABLATIONS.json", {"benchmark_id": x1.get("benchmark_id"), "ablations": ablations})
    if final_identity is None or final_release is None:
        save(output / "X2_3_FAILURE.json", {"failure_taxonomy": "NO_RESCUE_HYPOTHESIS_PASSED_FROZEN_DECODER", "ablations": ablations})
        return
    identity_path, release_path = output / "X2_3_RESCUED_IDENTITY.json", output / "X2_3_RELEASE.json"
    save(identity_path, final_identity)
    save(release_path, final_release)

    benchmark_root = test06.parents[1]
    cases = [
        (1, benchmark_root / "CANONICAL_EYE_TEST_01"),
        (2, benchmark_root / "CANONICAL_EYE_TEST_02"),
        (3, benchmark_root / "CANONICAL_EYE_TEST_03"),
        (4, benchmark_root / "CANONICAL_EYE_TEST_04"),
        (5, benchmark_root / "FRESH_EYE_TEST_05" / "CASE_000_FIRST150"),
    ]
    expectations = {1: 107, 2: 61, 3: 97, 4: 96, 5: 79}
    regression = []
    for number, benchmark in cases:
        old_x1_path, old_x2_path = baseline_paths(benchmark, number)
        old_x1, old_x2 = load(old_x1_path), load(old_x2_path)
        started = time.perf_counter()
        summary, identity, release = evaluate_ablation(old_x1, old_x2, "A3")
        baseline_frame = (old_x2.get("summary") or {}).get("strict_release_frame")
        new_frame = (release.get("summary") or {}).get("strict_release_frame") if release else baseline_frame
        old_flight = (old_x2.get("summary") or {}).get("trusted_flight_frames")
        new_flight = (release.get("summary") or {}).get("trusted_flight_frames") if release else old_flight
        regression.append({"benchmark": f"TEST{number:02d}", "baseline_strict_release": baseline_frame, "expected_strict_release": expectations[number], "new_strict_release": new_frame, "same": baseline_frame == new_frame == expectations[number], "rescue_triggered": summary["rescue_triggered"], "changed_frame_count": summary["changed_frames"], "baseline_trusted_flight": old_flight, "new_trusted_flight": new_flight, "trusted_flight_same": old_flight == new_flight, "unexpected_regression": baseline_frame != new_frame or old_flight != new_flight, "runtime_seconds": round(time.perf_counter() - started, 6)})
    save(output / "X2_3_REGRESSION_TEST01_05.json", {"results": regression, "unexpected_regression_count": sum(item["unexpected_regression"] for item in regression)})

    py = sys.executable
    x3_path, x4_path = output / "X2_3_X3_X3_7.json", output / "X2_3_X4_X4_7.json"
    subprocess.run([py, str(ROOT / "scripts" / "run_p_eye_x3_state_aware_fusion.py"), "--benchmark", str(test06), "--x1", str(identity_path), "--x2", str(release_path), "--output", str(x3_path)], cwd=ROOT, check=True)
    subprocess.run([py, str(ROOT / "scripts" / "run_p_eye_x4_trajectory_kinematic_identity.py"), "--benchmark", str(test06), "--x1", str(identity_path), "--x2", str(release_path), "--x3", str(x3_path), "--output", str(x4_path)], cwd=ROOT, check=True)
    video, keyframes = output / "TEST06_X2_3_BEFORE_AFTER.mp4", output / "TEST06_X2_3_KEYFRAMES.png"
    subprocess.run([py, str(ROOT / "scripts" / "render_p_eye_x2_3_before_after.py"), "--baseline-x1", str(x1_path), "--rescued-x1", str(identity_path), "--release", str(release_path), "--output", str(video), "--keyframes", str(keyframes)], cwd=ROOT, check=True)

    x3, x4 = load(x3_path), load(x4_path)
    no_regression = not any(item["unexpected_regression"] for item in regression)
    strict_ok = (final_release.get("summary") or {}).get("strict_release_status") == "ok"
    x3_ok = (x3.get("summary") or {}).get("trusted_flight_x3_status") == "AVAILABLE"
    x4_ok = (x4.get("summary") or {}).get("trusted_flight_x4_status") == "AVAILABLE"
    decision = "ACCEPT_CANDIDATE" if no_regression and strict_ok and x3_ok and x4_ok else "NEEDS_MORE_EVIDENCE"
    report = f"""# Failure

TEST06 frozen X1 locked to a persistent, Human-Ball-detached static RF-DETR locus. X2.2 therefore observed no supported contact and abstained.

# Hypothesis

A conditional pre-release candidate-trajectory search can break the circular dependency by adding pose-conditioned Human-Ball evidence before reusing the unchanged X2.2 decoder.

# Method

X2.3 triggers only after frozen decoder abstention, negligible contact coverage, adequate X1 coverage, persistent wrist detachment, and a multi-frame alternative. It reuses X1 clustered candidates and X3.7 normalized reachability/motion/size primitives. Appearance remains a weak cue. Static risk applies only to stationary hypotheses disconnected from interaction.

# Ablations

```json
{json.dumps(ablations, ensure_ascii=False, indent=2)}
```

# Regression

TEST01–05 are regression-only. Unexpected regressions: {sum(item['unexpected_regression'] for item in regression)}.

```json
{json.dumps(regression, ensure_ascii=False, indent=2)}
```

# TEST06

TEST06 is a development/failure source. X2.3 triggered automatically, changed {(final_identity.get('summary') or {}).get('x2_3_changed_frame_count')} frames, and produced strict release {(final_release.get('summary') or {}).get('strict_release_frame')} with epoch {(final_release.get('summary') or {}).get('release_epoch_frames')}. X3 TrustedFlight: {(x3.get('summary') or {}).get('trusted_flight_x3_status')}; X4 TrustedFlight: {(x4.get('summary') or {}).get('trusted_flight_x4_status')}.

# Failure analysis

The frozen baseline abstention is preserved as historical evidence. The development rescue relies on persisted preferred-arm pose relations; missing pose, a single-frame alternative, or no valid frozen-decoder transition preserves X1.

# Scientific interpretation

The result supports the narrow mechanism that Human-Ball-conditioned identity search can resolve this failure class. It does not establish broad generalization. TEST07 remains untouched as the future fresh held-out examination.

# Decision

{decision}
"""
    (output / "X2_3_EXPERIMENT_REPORT.md").write_text(report, encoding="utf-8")
    save(output / "X2_3_EXPERIMENT_SUMMARY.json", {"decision": decision, "ablations": ablations, "regression": regression, "test06": {"strict_release": (final_release.get("summary") or {}).get("strict_release_frame"), "release_epoch": (final_release.get("summary") or {}).get("release_epoch_frames"), "trusted_flight_x3": (x3.get("summary") or {}).get("trusted_flight_x3_status"), "trusted_flight_x4": (x4.get("summary") or {}).get("trusted_flight_x4_status")}})


if __name__ == "__main__":
    main()
