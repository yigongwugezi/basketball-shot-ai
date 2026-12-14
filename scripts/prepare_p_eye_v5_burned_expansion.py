#!/usr/bin/env python3
"""Mine one preregistered development clip from each of five unused sources."""
from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

import torch  # Keep the known Windows DLL import order.
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mine_shot_candidates import DEFAULT_CONFIG, mine, write_clips

POOL = Path(r"local/data/raw/fresh_source_pool_20260910")
OUT = Path(r"local/data/benchmarks/P-EYE-01/V5_CROSS_SOURCE_REGRESSION/BURNED_EXPANSION_V1")
PLAN = OUT.parent / "BURNED_EXPANSION_PLAN_V1.json"


def save_selected(selected: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "FROZEN_SELECTED_CLIPS_V1.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "schema_version": "P_EYE_V5_BURNED_EXPANSION_SELECTED_CLIPS_V1",
        "plan": str(PLAN),
        "p_eye_inference_run": False,
        "cases": selected,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    manifest = json.loads((POOL / "FRESH_SOURCE_POOL_20260910_MANIFEST.json").read_text(encoding="utf-8"))
    by_bv = {row["bv"]: row for row in manifest["files"] if row.get("page") == 1}
    model = YOLO(str(ROOT / "yolo11n-pose.pt"))
    selected = []
    for bv in plan["source_bvs"]:
        row = by_bv[bv]
        source = {
            "source_id": bv,
            "absolute_path": str(POOL / row["filename"]),
            "sha256": row["sha256"],
            "fps": float(row["fps"]),
            "frame_count": min(int(row["decoded_frames"]), round(float(row["fps"]) * 120)),
            "width_px": int(row["width"]),
            "height_px": int(row["height"]),
        }
        candidates, summary = mine(source, DEFAULT_CONFIG, model)
        if args.inventory_only:
            inventory = OUT / "ALL_CANDIDATES_V1"
            inventory.mkdir(parents=True, exist_ok=True)
            (inventory / f"{bv}.json").write_text(json.dumps({
                "source": source, "summary": summary, "candidates": candidates,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"{bv}: inventory proposals={summary['proposal_count']}", flush=True)
            continue
        best = max(candidates, key=lambda item: (float(item["proposal_score"]), -int(item["clip_start_frame"])), default=None)
        if best is not None:
            write_clips(source, [best], OUT / "clips")
        selected.append({"bv": bv, "source": source, "mining_summary": summary, "selected": best})
        save_selected(selected)
        print(f"{bv}: proposals={summary['proposal_count']} selected={None if best is None else best['candidate_id']}", flush=True)


if __name__ == "__main__":
    main()
