"""Development-only replay of small temporal penalties in the product release score."""

import inspect
import json
from pathlib import Path

import backend.main as product


ROOT = Path(__file__).resolve().parents[1]
FRESH = ROOT / "artifacts/product_release_samples_fresh_v3_manifest_corrected_20260921.json"
CONTROLS = Path(r"local/data/tmp/product_sampled_frames_20260920.json")
OUTPUT = ROOT / "artifacts/product_release_late_candidate_penalty_20260921.json"
WEIGHTS = (0.0, 0.15, 0.25, 0.35, 0.5)


def scorer(weight, ball_aware=False):
    source = inspect.getsource(product.estimate_release_from_sampled_frames)
    target = "score += 0.20 * wrist_rise_score"
    if source.count(target) != 1:
        raise RuntimeError("Product scoring source changed; review this ablation")
    penalty = (
        f"{weight} * item['index'] / max(max_index, 1)"
        + (" if item['ball_wrist_distance'] is None else 0.0" if ball_aware else "")
    )
    replacement = target + f"\n        score -= {penalty}"
    namespace = vars(product).copy()
    exec(source.replace(target, replacement), namespace)
    return namespace["estimate_release_from_sampled_frames"]


def main():
    fresh = json.loads(FRESH.read_text(encoding="utf-8"))["cases"]
    old_cache = json.loads(CONTROLS.read_text(encoding="utf-8"))
    groups = {"fresh": fresh}
    groups.update({name: [row for row in old_cache if row["set"] == name]
                   for name in ("clean", "burned", "cross")})
    output = {
        "penalty": "weight * sampled_frame_index / clip_max_index",
        "variants": "all candidates, or only candidates with no sampled general ball box",
        "weights": {},
    }
    for weight in WEIGHTS:
        for ball_aware in (False, True):
            estimate = scorer(weight, ball_aware)
            key = f"{weight}-no_ball_only" if ball_aware else str(weight)
            output["weights"][key] = {}
            for name, cases in groups.items():
                rows = []
                for case in cases:
                    frame = estimate(case["sampled"], case["fallback"], case["max_index"])["release"]["frame_index"]
                    reference = case.get("reference_frame") if name == "fresh" else case["reference"]
                    rows.append({"case": case["case"], "reference": reference, "selected": frame})
                errors = [abs(row["selected"] - row["reference"]) for row in rows
                          if row["reference"] is not None]
                output["weights"][key][name] = {
                    "mean_absolute_error": round(sum(errors) / len(errors), 3),
                    "within_3": sum(error <= 3 for error in errors),
                    "over_10": sum(error > 10 for error in errors),
                    "rows": rows,
                }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    for weight, groups in output["weights"].items():
        print(weight, {name: (item["mean_absolute_error"], item["within_3"])
                       for name, item in groups.items()}, flush=True)


if __name__ == "__main__":
    main()
