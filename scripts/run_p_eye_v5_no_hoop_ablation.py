#!/usr/bin/env python3
"""Test whether V5 can terminate safely without external hoop evidence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch  # Keep the known Windows DLL import order.

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_p_eye_fresh_v4_event_event_tapnext import build_identity, full_pool
from scripts.run_p_eye_fresh_v4_interaction_anchor import interaction_anchor
from scripts.run_p_eye_fresh_v5_flight_lifecycle import extend_after_visibility_loss

ROOT = Path(r"local/data/benchmarks/P-EYE-01/V5_CROSS_SOURCE_REGRESSION")
NAMES = ("SRC_DAY25", "SRC_IMMERSIVE_NIGHT", "SRC_BV1UG_PORTRAIT")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    rows = []
    for name in NAMES:
        case = ROOT / name
        base = case / "eval" / "A2_BASELINE"
        prior = case / "eval" / "V5_CROSS_SOURCE"
        x1, x2 = load(base / "FIRST_PASS_X1.json"), load(base / "FIRST_PASS_X2_X2_2.json")
        event = int(load(prior / "RESULT.json")["event_frame"])
        anchor, _ = interaction_anchor(x1, x2, event)
        pools = full_pool(x1)
        trace = {int(frame): row for frame, row in load(prior / "TAPNEXT_TRACE.json").items()}
        v4, detail = build_identity(x1, x2, pools, anchor, trace)
        first_lost = next((row["frame"] for row in detail if row.get("status") == "OUT_OF_VIEW_OR_TRACKER_NOT_VISIBLE"), None)
        identity, lifecycle, terminal = extend_after_visibility_loss(x1, v4, pools, event, first_lost, None)
        out = case / "eval" / "V5_NO_HOOP"
        save(out / "IDENTITY.json", identity)
        result = {
            "benchmark": name,
            "first_tracker_not_visible": first_lost,
            "terminal_frame": terminal,
            "last_identity_frame": max((int(row["frame_index"]) for row in identity.get("track") or []), default=None),
            "lifecycle_tail": lifecycle[-12:],
            "ground_truth_read": False,
        }
        save(out / "RESULT.json", result)
        rows.append(result)
        print(json.dumps(result, ensure_ascii=False))
    save(ROOT / "V5_NO_HOOP_ABLATION.json", {"cases": rows, "ground_truth_read": False})


if __name__ == "__main__":
    main()
