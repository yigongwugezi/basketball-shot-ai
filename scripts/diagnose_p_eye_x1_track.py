#!/usr/bin/env python3
"""Diagnose identity discontinuities in a P-EYE-X1 fusion output."""
from __future__ import annotations

import argparse
import json
from math import hypot
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fusion_json", type=Path)
    parser.add_argument("--max-speed-short-sides-per-second", type=float, default=100.0)
    parser.add_argument("--fallback-fps", type=float, default=30.0)
    args = parser.parse_args()

    payload = json.loads(args.fusion_json.read_text(encoding="utf-8"))
    observed = [
        row for row in payload.get("track", [])
        if row.get("center_x_px") is not None and row.get("center_y_px") is not None
        and row.get("observation_type") != "INTERPOLATED"
    ]
    breaks = []
    for a, b in zip(observed, observed[1:]):
        gap = max(1, int(b["frame_index"]) - int(a["frame_index"]))
        if a.get("timestamp") is not None and b.get("timestamp") is not None and abs(float(b["timestamp"]) - float(a["timestamp"])) > 1e-9:
            dt = abs(float(b["timestamp"]) - float(a["timestamp"]))
        else:
            dt = gap / max(args.fallback_fps, 1e-6)
        displacement = hypot(float(b["center_x_px"]) - float(a["center_x_px"]), float(b["center_y_px"]) - float(a["center_y_px"]))
        sizes = [float(x) for x in (a.get("apparent_short_side_px"), b.get("apparent_short_side_px")) if x is not None]
        if not sizes:
            continue
        scale = max(sum(sizes) / len(sizes), 1.0)
        speed_short_sides_per_second = displacement / scale / max(dt, 1e-9)
        if speed_short_sides_per_second > args.max_speed_short_sides_per_second:
            breaks.append({
                "from_frame": a["frame_index"],
                "to_frame": b["frame_index"],
                "displacement_px": round(displacement, 3),
                "mean_short_side_px": round(scale, 3),
                "speed_short_sides_per_second": round(speed_short_sides_per_second, 3),
            })

    print(json.dumps({
        "contract_version": payload.get("contract_version"),
        "track_start_frame": payload.get("summary", {}).get("track_start_frame"),
        "track_end_frame": payload.get("summary", {}).get("track_end_frame"),
        "identity_break_count": len(breaks),
        "identity_breaks": breaks,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
