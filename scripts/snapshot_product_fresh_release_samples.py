"""Capture product release scorer inputs from the correctly mapped Fresh V3 clips."""

import json
from pathlib import Path

import backend.main as product
from scripts.evaluate_product_release_candidates import fresh_cases


ROOT = Path(__file__).resolve().parents[1]
EXAM = Path(r"local/data/benchmarks/P-EYE-01/FRESH_EXAM_V3_SOURCE_01")
OUTPUT = ROOT / "artifacts/product_release_samples_fresh_v3_manifest_corrected_20260921.json"


def main():
    labels = json.loads((EXAM / "FRESH_V3_RELEASE_GT_V1.json").read_text(encoding="utf-8"))
    frozen = json.loads((EXAM / "FROZEN_FRESH25.json").read_text(encoding="utf-8"))
    cases = fresh_cases(labels, frozen)
    original = product.estimate_release_from_sampled_frames
    rows = []
    for case in cases:
        sampled_input = {}

        def capture(sampled, fallback, max_index):
            sampled_input.update({"sampled": sampled, "fallback": fallback, "max_index": max_index})
            return original(sampled, fallback, max_index)

        product.estimate_release_from_sampled_frames = capture
        try:
            selection = product.candidate_frame_indices(
                case["clip"], product.video_metadata(case["clip"])
            )["release"]
        finally:
            product.estimate_release_from_sampled_frames = original
        rows.append({
            "case": case["case"], "candidate_id": case["candidate_id"],
            "clip_sha256": case["clip_sha256"], "reference_frame": case["release_frame"],
            "selected_frame": selection["frame_index"], **sampled_input,
        })
        print(case["case"], selection["frame_index"], flush=True)
    OUTPUT.write_text(json.dumps({"cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
