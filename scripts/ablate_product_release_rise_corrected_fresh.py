"""Replay exact product release scorer with the wrist-rise bonus removed."""

import inspect
import json
from pathlib import Path

import backend.main as product


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts/product_release_samples_fresh_v3_manifest_corrected_20260921.json"
OUTPUT = ROOT / "artifacts/product_release_rise_ablation_fresh_v3_manifest_corrected_20260921.json"
OLD_CACHE = Path(r"local/data/tmp/product_sampled_frames_20260920.json")


def scorer_without_rise():
    source = inspect.getsource(product.estimate_release_from_sampled_frames)
    original = "score += 0.20 * wrist_rise_score"
    if source.count(original) != 1:
        raise RuntimeError("Product scoring source changed; review this ablation")
    namespace = vars(product).copy()
    exec(source.replace(original, "score += 0.0 * wrist_rise_score"), namespace)
    return namespace["estimate_release_from_sampled_frames"]


def summarize(rows, field):
    eligible = [row for row in rows if row["reference_frame"] is not None]
    errors = [abs(row[field] - row["reference_frame"]) for row in eligible]
    return {"mean_absolute_error_frames": round(sum(errors) / len(errors), 4),
            "within_3_frames": sum(error <= 3 for error in errors),
            "more_than_10_frames": sum(error > 10 for error in errors)}


def main():
    source = json.loads(INPUT.read_text(encoding="utf-8"))
    no_rise = scorer_without_rise()
    rows = []
    for case in source["cases"]:
        args = (case["sampled"], case["fallback"], case["max_index"])
        baseline = product.estimate_release_from_sampled_frames(*args)["release"]["frame_index"]
        if baseline != case["selected_frame"]:
            raise RuntimeError(f"Replay mismatch for case {case['case']}: {baseline}")
        rows.append({"case": case["case"], "candidate_id": case["candidate_id"],
                     "reference_frame": case["reference_frame"], "current": baseline,
                     "no_wrist_rise": no_rise(*args)["release"]["frame_index"]})
    controls = {}
    for group in ("clean", "burned", "cross"):
        control_rows = []
        for case in json.loads(OLD_CACHE.read_text(encoding="utf-8")):
            if case["set"] != group:
                continue
            args = (case["sampled"], case["fallback"], case["max_index"])
            baseline = product.estimate_release_from_sampled_frames(*args)["release"]["frame_index"]
            control_rows.append({"case": case["case"], "reference_frame": case["reference"],
                                 "cached_selected_frame": case["selected"],
                                 "current": baseline,
                                 "no_wrist_rise": no_rise(*args)["release"]["frame_index"]})
        controls[group] = {"current": summarize(control_rows, "current"),
                           "no_wrist_rise": summarize(control_rows, "no_wrist_rise"),
                           "cases": control_rows}
    payload = {"current": summarize(rows, "current"),
               "no_wrist_rise": summarize(rows, "no_wrist_rise"),
               "cases": rows, "controls": controls}
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"fresh": {"current": payload["current"], "no_wrist_rise": payload["no_wrist_rise"]},
                      "controls": {name: {"current": item["current"],
                                           "no_wrist_rise": item["no_wrist_rise"]}
                                   for name, item in controls.items()}}, ensure_ascii=False))
    print("changed", [row for row in rows if row["current"] != row["no_wrist_rise"]])


if __name__ == "__main__":
    main()
