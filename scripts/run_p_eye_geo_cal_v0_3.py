from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.p_eye_geo_cal_v0 import CalConfig
from backend.p_eye_geo_cal_v0_3 import UncertaintyConfig, run_geo_cal_v0_3


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run P-EYE-GEO-CAL V0.3 uncertainty/anchor-semantics audit.")
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--anchors", type=Path)
    ap.add_argument("--x2", type=Path)
    ap.add_argument("--geo", type=Path)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()

    b = args.benchmark.resolve()
    pred = b / "predictions"
    manifest = load(b / "canonical_manifest.json")
    anchors = load(args.anchors.resolve() if args.anchors else b / "geo_calibration_anchors_v0_2.json")
    x2 = load(args.x2.resolve() if args.x2 else pred / "FIRST_PASS_X2_X2_2.json")
    geo = load(args.geo.resolve() if args.geo else pred / "p_eye_geo_v0_1.json")
    ucfg = UncertaintyConfig(samples_per_semantic=max(8, int(args.samples)))
    out = run_geo_cal_v0_3(anchors, manifest, x2, geo, CalConfig(), ucfg)
    dest = args.output.resolve() if args.output else pred / "p_eye_geo_cal_v0_3.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(dest), **out["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
