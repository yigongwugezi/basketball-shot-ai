"""Development-only pose check for a false shot in Fresh V3 case 9."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import main as product

FRESH = ROOT / "artifacts/product_release_samples_fresh_v3_manifest_corrected_20260921.json"
FRESH_PATHS = ROOT / "artifacts/product_release_candidates_fresh_v3_manifest_corrected_20260921.json"
CONTROLS = Path(r"local/data/tmp/product_sampled_frames_20260920.json")
OUTPUT = ROOT / "artifacts/product_release_wrist_height_ablation_20260921.json"


def main() -> None:
    fresh = json.loads(FRESH.read_text(encoding="utf-8"))["cases"]
    fresh_paths = {row["case"]: row["clip_path"] for row in json.loads(FRESH_PATHS.read_text(encoding="utf-8"))["cases"]}
    controls = json.loads(CONTROLS.read_text(encoding="utf-8"))
    selected = [
        {
            "set": "fresh",
            "case": row["case"],
            "eligible": row["reference_frame"] is not None,
            "frame": row["selected_frame"],
            "video": fresh_paths[row["case"]],
        }
        for row in fresh
    ]
    selected.extend(
        {
            "set": row["set"],
            "case": row["case"],
            "eligible": True,
            "frame": row["selected"],
            "video": row["video"],
        }
        for row in controls if row["set"] in ("clean", "burned", "cross")
    )
    sample_lookup = {(row["set"], row["case"]): row["sampled"] for row in controls}
    sample_lookup.update({("fresh", row["case"]): row["sampled"] for row in fresh})
    results = []
    for start in range(0, len(selected), 8):
        batch = selected[start:start + 8]
        frames = [product.read_frame(Path(row["video"]), row["frame"]) for row in batch]
        poses = product.detect_poses(frames)
        for row, pose in zip(batch, poses):
            output = {key: value for key, value in row.items() if key != "video"}
            sampled = sample_lookup[row["set"], row["case"]]
            position = next((i for i, item in enumerate(sampled) if item["index"] == row["frame"]), None)
            if position is not None and position + 1 < len(sampled):
                wrist_y = sampled[position]["wrist_y"]
                next_wrist_y = sampled[position + 1]["wrist_y"]
                output["next_sample_wrist_drop_px"] = round(next_wrist_y - wrist_y, 2) if wrist_y is not None and next_wrist_y is not None else None
            if pose:
                kp = pose["keypoints"]
                side = pose["metrics"].get("shooting_side")
                wrist_index = 9 if side == "left" else 10 if side == "right" else None
                shoulder_index = 5 if side == "left" else 6 if side == "right" else None
                if wrist_index is not None and all(product.visible(kp, i) for i in (wrist_index, shoulder_index, 5, 6, 11, 12)):
                    shoulder_y = (kp[5]["y"] + kp[6]["y"]) / 2
                    hip_y = (kp[11]["y"] + kp[12]["y"]) / 2
                    torso = hip_y - shoulder_y
                    output["wrist_above_shoulder_torso_units"] = round((kp[shoulder_index]["y"] - kp[wrist_index]["y"]) / torso, 3) if torso > 1 else None
                    output["wrist_above_nose"] = bool(product.visible(kp, 0) and kp[wrist_index]["y"] < kp[0]["y"])
                    output["shooting_side"] = side
            results.append(output)
        print(f"processed {min(start + 8, len(selected))}/{len(selected)}", flush=True)
    OUTPUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for group in ("fresh", "clean", "burned", "cross"):
        print(group, [(row["case"], row.get("wrist_above_shoulder_torso_units")) for row in results if row["set"] == group])


if __name__ == "__main__":
    main()
