#!/usr/bin/env python3
"""Materialize a frozen proposal selection as short P-EYE benchmark clips."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch  # Keep the known Windows DLL import order.

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.mine_shot_candidates import write_clips


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = load(args.selection)["cases"]
    mapped = []
    for selected in rows:
        inventory = load(args.inventory / f"{selected['bv']}.json")
        candidate = next(row for row in inventory["candidates"] if row["candidate_id"] == selected["candidate_id"])
        write_clips(inventory["source"], [candidate], args.output / "clips")
        mapped.append({
            "benchmark": candidate["candidate_id"],
            "proposal_peak_frame": int(candidate["proposal_peak_frame"]) - int(candidate["clip_start_frame"]),
            "parent_proposal_peak_frame": int(candidate["proposal_peak_frame"]),
            "clip_start_frame": int(candidate["clip_start_frame"]),
            "selection_frozen_before_inference": True,
        })
        print(candidate["candidate_id"], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "PARENT_EVENT_LOCAL_MAP_V1.json").write_text(json.dumps({
        "schema_version": "P_EYE_PARENT_EVENT_LOCAL_MAP_V1",
        "source_selection": str(args.selection),
        "cases": mapped,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
