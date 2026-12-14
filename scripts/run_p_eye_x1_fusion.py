#!/usr/bin/env python3
"""Fuse existing P-EYE detector observations into one offline basketball track segment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.basketball_eye_fusion import FusionConfig, run_temporal_identity_fusion

DEFAULT_BENCHMARK = Path(r"local/data/benchmarks/P-EYE-01/CANONICAL_EYE_TEST_01")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--prediction", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--product-spatial-grouping", action="store_true")
    args = parser.parse_args()

    prediction_paths = list(args.prediction)
    if not prediction_paths:
        prediction_dir = args.benchmark / "predictions"
        preferred = [
            "current_general_ball_default.json",
            "release_ball_v2_default.json",
            "rf_detr_medium_official_default.json",
            "rf_detr_large_official_default.json",
            "dfine_l_official_default.json",
            "wasb_official_default.json",
            "tracknetv2_official_default.json",
            "restracknetv2_official_default.json",
            "monotrack_official_default.json",
        ]
        prediction_paths = [prediction_dir / name for name in preferred if (prediction_dir / name).is_file()]
    if not prediction_paths:
        raise FileNotFoundError("No detector prediction JSONs were supplied or discovered")

    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in prediction_paths]
    result = run_temporal_identity_fusion(payloads, FusionConfig(product_spatial_grouping=args.product_spatial_grouping))
    result["input_predictions"] = [str(path) for path in prediction_paths]

    destination = args.output or (args.benchmark / "predictions" / "p_eye_x1_temporal_identity_fusion_v0_1.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(destination), **result["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
