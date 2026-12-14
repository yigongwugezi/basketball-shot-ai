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

from backend.p_eye_state_aware_fusion import (
    CONTRACT_VERSION,
    StateAwareFusionConfig,
    run_state_aware_offline_fusion,
    trusted_flight_from_x3,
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
        description="Run P-EYE X3.5 temporal-physics-bridge state-aware offline fusion regression."
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--x1", type=Path)
    parser.add_argument("--x2", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    benchmark = args.benchmark.resolve()
    manifest_path = benchmark / "canonical_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Canonical manifest missing: {manifest_path}")
    manifest = load_json(manifest_path)

    x1_path = args.x1.resolve() if args.x1 else benchmark / "predictions" / "p_eye_x1_temporal_identity_fusion_v0_1.json"
    x2_path = args.x2.resolve() if args.x2 else benchmark / "predictions" / "p_eye_x2_human_ball_release_trusted_flight_v0_2.json"
    if not x1_path.is_file():
        raise FileNotFoundError(f"X1 result missing: {x1_path}")
    if not x2_path.is_file():
        raise FileNotFoundError(f"X2 result missing: {x2_path}")

    x1 = load_json(x1_path)
    x2 = load_json(x2_path)
    benchmark_id = str(manifest["benchmark_id"])
    for name, payload in (("X1", x1), ("X2", x2)):
        if payload.get("benchmark_id") != benchmark_id:
            raise RuntimeError(f"{name} benchmark mismatch: {payload.get('benchmark_id')} != {benchmark_id}")

    source_video = Path(manifest["source_video"])
    if not source_video.is_file():
        raise FileNotFoundError(f"Source video missing: {source_video}")
    actual_hash = sha256(source_video)
    expected_hash = str(manifest.get("source_video_sha256") or "")
    if expected_hash and actual_hash != expected_hash:
        raise RuntimeError("Source-video SHA256 no longer matches canonical manifest")
    for name, payload in (("X1", x1), ("X2", x2)):
        payload_hash = str(payload.get("source_video_sha256") or "")
        if payload_hash and payload_hash != actual_hash:
            raise RuntimeError(f"{name} belongs to a different source video")

    config = StateAwareFusionConfig()
    x3 = run_state_aware_offline_fusion(x1, x2, config)
    strict_release = ((x2.get("human_ball_release") or {}).get("strict_release") or {}).get("frame")
    trusted_x3 = trusted_flight_from_x3(x3, strict_release)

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
        **x3,
        "source_video": str(source_video),
        "release_epoch": x2.get("release_epoch"),
        "trusted_flight_x2": x2.get("trusted_flight"),
        "trusted_flight_x3": trusted_x3,
        "release_state": {
            "status": "WITHHELD_PENDING_GEOMETRY_REFINEMENT",
            "speed_mps": None,
            "elevation_angle_deg": None,
            "reason": (
                "X3.5 improves identity/state qualification only. Fused detector bbox size "
                "is still not accepted as measurement-grade basketball diameter."
            ),
        },
        "evaluation_policy": {
            "canonical_parameters_changed_after_result": False,
            "threshold_tuning_allowed": False,
            "training_allowed": False,
            "fine_tuning_allowed": False,
            "test01_test02_role": "REGRESSION_ONLY_AFTER_X3_V0_FAILURE_EXPOSURE",
            "test03_test04_role": "REGRESSION_ONLY_AFTER_X3_1_X3_2_FAILURE_EXPOSURE",
            "regression_only_benchmarks": sorted(regression_only_benchmarks),
            "fresh_held_out_claim_allowed": fresh_held_out_claim_allowed,
            "next_action_if_regression_fails": (
                "Do not tune on canonical clips; diagnose the structural failure and use separate development data."
            ),
        },
    }
    output["summary"] = {
        **x3["summary"],
        "strict_release_frame": strict_release,
        "release_epoch_frames": [
            (x2.get("release_epoch") or {}).get("lower_frame"),
            (x2.get("release_epoch") or {}).get("upper_frame"),
        ],
        "trusted_flight_x2_status": (x2.get("trusted_flight") or {}).get("status"),
        "trusted_flight_x3_status": trusted_x3.get("status"),
        "trusted_flight_x3_frames": [trusted_x3.get("start_frame"), trusted_x3.get("end_frame")],
        "trusted_flight_x3_point_count": trusted_x3.get("point_count"),
        "metric_values_withheld": True,
    }

    output_path = args.output.resolve() if args.output else benchmark / "predictions" / "p_eye_x3_state_aware_offline_fusion_v0_5.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(output_path), **output["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
