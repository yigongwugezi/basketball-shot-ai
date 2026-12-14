from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_trajectory_kinematic_identity import (
    CONTRACT_VERSION,
    TrajectoryKinematicConfig,
    run_trajectory_kinematic_identity,
    trusted_flight_from_x4,
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run P-EYE X4 V0 trajectory-level kinematic identity refinement."
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--x1", type=Path)
    parser.add_argument("--x2", type=Path)
    parser.add_argument("--x3", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    benchmark = args.benchmark.resolve()
    manifest_path = benchmark / "canonical_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Canonical manifest missing: {manifest_path}")
    manifest = load_json(manifest_path)

    x1_path = args.x1.resolve() if args.x1 else benchmark / "predictions" / "p_eye_x1_temporal_identity_fusion_v0_1.json"
    x2_path = args.x2.resolve() if args.x2 else benchmark / "predictions" / "p_eye_x2_human_ball_release_trusted_flight_v0_2.json"
    x3_path = args.x3.resolve() if args.x3 else benchmark / "predictions" / "p_eye_x3_state_aware_offline_fusion_v0_7.json"
    for name, path in (("X1", x1_path), ("X2", x2_path), ("X3", x3_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{name} result missing: {path}")

    x1 = load_json(x1_path)
    x2 = load_json(x2_path)
    x3 = load_json(x3_path)
    benchmark_id = str(manifest["benchmark_id"])
    for name, payload in (("X1", x1), ("X2", x2), ("X3", x3)):
        if payload.get("benchmark_id") != benchmark_id:
            raise RuntimeError(f"{name} benchmark mismatch: {payload.get('benchmark_id')} != {benchmark_id}")

    source_video = Path(manifest["source_video"])
    if not source_video.is_file():
        raise FileNotFoundError(f"Source video missing: {source_video}")
    actual_hash = sha256(source_video)
    expected_hash = str(manifest.get("source_video_sha256") or "")
    if expected_hash and actual_hash != expected_hash:
        raise RuntimeError("Source-video SHA256 no longer matches canonical manifest")
    for name, payload in (("X1", x1), ("X2", x2), ("X3", x3)):
        payload_hash = str(payload.get("source_video_sha256") or "")
        if payload_hash and payload_hash != actual_hash:
            raise RuntimeError(f"{name} belongs to a different source video")

    config = TrajectoryKinematicConfig()
    x4 = run_trajectory_kinematic_identity(x1, x2, x3, config)
    strict_release = ((x2.get("human_ball_release") or {}).get("strict_release") or {}).get("frame")
    trusted_x4 = trusted_flight_from_x4(x4, strict_release)

    regression_only_benchmarks = {
        "CANONICAL_EYE_TEST_01",
        "CANONICAL_EYE_TEST_02",
        "CANONICAL_EYE_TEST_03",
        "CANONICAL_EYE_TEST_04",
    }
    fresh_held_out_claim_allowed = (
        benchmark_id not in regression_only_benchmarks
        and bool(manifest.get("held_out_test"))
        and not bool(manifest.get("training_allowed"))
        and not bool(manifest.get("fine_tuning_allowed"))
        and not bool(manifest.get("threshold_tuning_allowed"))
    )

    output = {
        **x4,
        "source_video": str(source_video),
        "x1_result": str(x1_path),
        "x2_result": str(x2_path),
        "x3_result": str(x3_path),
        "release_epoch": x2.get("release_epoch"),
        "trusted_flight_x3": x3.get("trusted_flight_x3"),
        "trusted_flight_x4": trusted_x4,
        "release_state": {
            "status": "WITHHELD_PENDING_GEOMETRY_REFINEMENT",
            "speed_mps": None,
            "elevation_angle_deg": None,
            "reason": (
                "X4 refines trajectory identity in image space. Geometry still requires "
                "source-frame basketball diameter/shape refinement before metric release-state output."
            ),
        },
        "evaluation_policy": {
            "canonical_parameters_changed_after_result": False,
            "threshold_tuning_allowed": False,
            "training_allowed": False,
            "fine_tuning_allowed": False,
            "test01_test02_test03_test04_role": "REGRESSION_ONLY",
            "regression_only_benchmarks": sorted(regression_only_benchmarks),
            "fresh_held_out_claim_allowed": fresh_held_out_claim_allowed,
            "next_action_if_regression_fails": (
                "Diagnose structural trajectory failure. Do not tune X4 numeric parameters on canonical clips."
            ),
        },
    }
    output["summary"] = {
        **x4.get("summary", {}),
        "strict_release_frame": strict_release,
        "trusted_flight_x3_status": (x3.get("trusted_flight_x3") or {}).get("status"),
        "trusted_flight_x4_status": trusted_x4.get("status"),
        "trusted_flight_x4_frames": [trusted_x4.get("start_frame"), trusted_x4.get("end_frame")],
        "trusted_flight_x4_point_count": trusted_x4.get("point_count"),
        "metric_values_withheld": True,
    }

    output_path = args.output.resolve() if args.output else benchmark / "predictions" / "p_eye_x4_trajectory_kinematic_identity_v0_7.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(output_path), "contract_version": CONTRACT_VERSION, **output["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
