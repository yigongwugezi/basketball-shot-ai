#!/usr/bin/env python3
"""Post-hoc minimal state-router analysis over frozen feasibility outputs."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


FLOOR = 0.01
ROUTES = {
    "interaction": ["raw", "unsharp_1p0"],
    "flight": ["raw", "contrast_1p25", "clahe_c3_g8"],
    "uncertain": ["raw"],
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def state(row: dict) -> str:
    if row.get("free_flight") is True:
        return "flight"
    if row.get("near_hand") is True or row.get("occluded") is True:
        return "interaction"
    return "uncertain"


def choose(row: dict) -> dict:
    route = state(row)
    view = max(ROUTES[route], key=lambda name: row["views"][name]["selected_confidence"])
    return {"state": route, "view": view, **row["views"][view]}


def render(output: Path, by_source: dict, totals: dict) -> None:
    sources = list(by_source)
    canvas = np.full((180 + 58 * len(sources), 900, 3), 255, np.uint8)
    cv2.putText(canvas, "Minimal state router (burned offline proxy)", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, .8, (20, 20, 20), 2)
    cv2.putText(canvas, "raw", (370, 80), cv2.FONT_HERSHEY_SIMPLEX, .55, (80, 80, 80), 1)
    cv2.putText(canvas, "router", (610, 80), cv2.FONT_HERSHEY_SIMPLEX, .55, (80, 80, 80), 1)
    maximum = max(1, max(x["frames"] for x in by_source.values()))
    for i, source in enumerate(sources):
        item = by_source[source]
        y = 125 + 58 * i
        cv2.putText(canvas, source, (25, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1)
        cv2.rectangle(canvas, (270, y - 20), (270 + round(220 * item["raw_true_at_0.01"] / maximum), y), (180, 120, 60), -1)
        cv2.rectangle(canvas, (510, y - 20), (510 + round(220 * item["router_true_at_0.01"] / maximum), y), (60, 150, 60), -1)
        cv2.putText(canvas, str(item["raw_true_at_0.01"]), (465, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1)
        cv2.putText(canvas, str(item["router_true_at_0.01"]), (750, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1)
    y = 155 + 58 * len(sources)
    cv2.putText(canvas, f"TOTAL raw {totals['raw_true_at_0.01']}/{totals['frames']} -> router {totals['router_true_at_0.01']}/{totals['frames']}", (25, y), cv2.FONT_HERSHEY_SIMPLEX, .7, (20, 20, 20), 2)
    cv2.imwrite(str(output / "ROUTER_CROSS_SOURCE.png"), canvas)


def main(source: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    data = load(source)
    rows = data["frames"]
    decisions = []
    grouped = defaultdict(list)
    for row in rows:
        selected = choose(row)
        record = {"annotation_id": row["annotation_id"], "source_group": row["source_group"], **selected}
        decisions.append(record)
        grouped[row["source_group"]].append((row, selected))

    by_source = {}
    for source_group, items in sorted(grouped.items()):
        raw = sum(row["views"]["raw"]["best_true_confidence"] >= FLOOR for row, _ in items)
        routed = sum(selected["selected_is_true"] and selected["selected_confidence"] >= FLOOR for _, selected in items)
        false = sum((not selected["selected_is_true"]) and selected["selected_confidence"] >= FLOOR for _, selected in items)
        by_source[source_group] = {"frames": len(items), "raw_true_at_0.01": raw, "router_true_at_0.01": routed, "gain": routed - raw, "false_gate_selections_at_0.01": false}

    raw = sum(row["views"]["raw"]["best_true_confidence"] >= FLOOR for row in rows)
    routed = sum(x["selected_is_true"] and x["selected_confidence"] >= FLOOR for x in decisions)
    false = sum((not x["selected_is_true"]) and x["selected_confidence"] >= FLOOR for x in decisions)
    lost = sum(row["views"]["raw"]["best_true_confidence"] >= FLOOR and not (selected["selected_is_true"] and selected["selected_confidence"] >= FLOOR) for row, selected in zip(rows, decisions))
    improved_sources = sum(x["gain"] > 0 for x in by_source.values())
    route_counts = {route: sum(x["state"] == route for x in decisions) for route in ROUTES}
    inference_views = sum(len(ROUTES[x["state"]]) for x in decisions)
    full_views = len(rows) * len(data["predeclaration"]["operators"])
    totals = {
        "frames": len(rows), "raw_true_at_0.01": raw, "router_true_at_0.01": routed,
        "gain": routed - raw, "false_gate_selections_at_0.01": false,
        "lost_raw_hits_at_0.01": lost, "improved_source_groups": improved_sources,
        "route_counts": route_counts, "detector_view_evaluations": inference_views,
        "vs_full_oracle_view_evaluations": full_views,
        "relative_view_compute": round(inference_views / full_views, 4),
    }
    payload = {
        "schema_version": "P_EYE_MINIMAL_STATE_PHOTOMETRIC_ROUTER_V1",
        "scope": "post-hoc burned-data feasibility; state labels are annotation proxies for upstream lifecycle state",
        "source_results": str(source),
        "route_policy": ROUTES,
        "selection": "highest detector confidence inside frozen 1.5-diameter temporal gate among route-enabled views",
        "training": "none; deterministic rule, no sklearn/RL/backbone changes",
        "cross_source_method": "report every held-out source separately; no frame split and no fitted parameters",
        "totals": totals, "cross_source": by_source, "decisions": decisions,
        "recommendation": "DO_NOT_INTEGRATE_YET",
        "reason": "positive multi-source feasibility is only three recovered frames across two burned sources; one source contributes a single low-confidence interaction recovery and lifecycle states are annotation proxies",
    }
    save(output / "RESULTS.json", payload)
    lines = [
        "# P-EYE minimal state-aware photometric router V1", "",
        "Decision: **DO NOT INTEGRATE YET**", "",
        "This is a post-hoc, burned-data feasibility result. The lifecycle fields used here are annotation proxies, not proof that production upstream state estimates route correctly.", "",
        "## Minimal rule", "",
        "- interaction: raw + local unsharp(1.0)",
        "- flight: raw + local contrast(1.25) + local CLAHE(clip=3, grid=8)",
        "- uncertain: raw only", "",
        "Within each route, retain the highest-confidence proposal inside the frozen 1.5-ball-diameter temporal gate.", "",
        "## Outcome", "",
        f"Raw recall@.01: {raw}/{len(rows)}. Router: {routed}/{len(rows)} (gain {routed - raw:+d}); false gate selections: {false}; lost raw hits: {lost}.",
        f"Source groups with positive gain: {improved_sources}/{len(by_source)}. Routed detector views: {inference_views} versus {full_views} for the 10-view feasibility oracle ({100 * inference_views / full_views:.1f}%).", "",
        "| Source | N | Raw | Router | Gain | False gate selections |", "|---|---:|---:|---:|---:|---:|",
    ]
    for source_group, item in by_source.items():
        lines.append(f"| {source_group} | {item['frames']} | {item['raw_true_at_0.01']} | {item['router_true_at_0.01']} | {item['gain']:+d} | {item['false_gate_selections_at_0.01']} |")
    lines += ["", "## Integration recommendation", "", payload["reason"].capitalize() + ". Keep this branch offline. The next legitimate evidence would be a separately declared, non-burned multi-source validation executed by the main line; this task does not open or create a fresh exam."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render(output, by_source, totals)
    print(json.dumps(totals, ensure_ascii=False, indent=2))


def self_test() -> None:
    assert state({"free_flight": True, "near_hand": True}) == "flight"
    assert state({"free_flight": None, "near_hand": True}) == "interaction"
    assert state({"free_flight": None, "near_hand": None, "occluded": None}) == "uncertain"
    assert max(len(x) for x in ROUTES.values()) == 3


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not all((args.source, args.output)):
            parser.error("--source and --output are required")
        main(args.source, args.output)
