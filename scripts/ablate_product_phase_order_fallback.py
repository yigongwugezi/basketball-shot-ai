"""Replay a phase-order repair without changing the product selector."""

import inspect
import json
from pathlib import Path

import backend.main as product


ROOT = Path(__file__).resolve().parents[1]
FRESH = ROOT / "artifacts/product_release_samples_fresh_v3_manifest_corrected_20260921.json"
CONTROLS = Path(r"local/data/tmp/product_sampled_frames_20260920.json")
OUTPUT = ROOT / "artifacts/product_phase_order_fallback_ablation_20260921.json"


def repaired_selector():
    source = inspect.getsource(product.estimate_release_from_sampled_frames)
    original = 'setup_index = setup_pool[0]["index"] if setup_pool else fallback["setup"]["frame_index"]'
    replacement = '''setup_index = setup_pool[0]["index"] if setup_pool else fallback["setup"]["frame_index"]
    if not setup_pool and len(before_release) > 1:
        setup_index = before_release[0]["index"]
        later_dip = [item for item in before_release[1:] if item["knee"] is not None]
        if later_dip:
            dip_index = min(later_dip, key=lambda item: item["knee"])["index"]'''
    if source.count(original) != 1:
        raise RuntimeError("Product scoring source changed; review this ablation")
    namespace = vars(product).copy()
    exec(source.replace(original, replacement), namespace)
    return namespace["estimate_release_from_sampled_frames"]


def main():
    fresh = json.loads(FRESH.read_text(encoding="utf-8"))["cases"]
    controls = json.loads(CONTROLS.read_text(encoding="utf-8"))
    groups = {"fresh": fresh}
    groups.update({name: [row for row in controls if row["set"] == name]
                   for name in ("clean", "burned", "cross")})
    repaired = repaired_selector()
    result = {}
    for group, rows in groups.items():
        compared = []
        for row in rows:
            args = (row["sampled"], row["fallback"], row["max_index"])
            old = product.estimate_release_from_sampled_frames(*args)
            new = repaired(*args)
            reference = row.get("reference_frame") if group == "fresh" else row["reference"]
            compared.append({
                "case": row["case"], "reference": reference,
                "old_release": old["release"]["frame_index"],
                "new_release": new["release"]["frame_index"],
                "old_method": old["release"]["selection_method"],
                "new_method": new["release"]["selection_method"],
                "new_phases": {key: new[key]["frame_index"] for key in product.FRAME_KEYS},
            })
        result[group] = compared
        eligible = [row for row in compared if row["reference"] is not None]
        for variant in ("old", "new"):
            errors = [abs(row[f"{variant}_release"] - row["reference"]) for row in eligible]
            print(group, variant, round(sum(errors) / len(errors), 3),
                  sum(error <= 3 for error in errors), flush=True)
        print("changed", [(row["case"], row["old_release"], row["new_release"])
                          for row in compared if row["old_release"] != row["new_release"]], flush=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
