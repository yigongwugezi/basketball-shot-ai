#!/usr/bin/env python3
"""Re-score the completed TAPNext++ oracle against independent release+5 GT."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch  # Required before sklearn on this Windows host.
import cv2
import numpy as np

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
OUT = DATA / "P_EYE_RECOVERY_V2"
SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")

# Oracle anchors are manual direct-ball candidates, independent of X1 winners.
ANCHORS = {
    5: (35, "f35:c0"), 7: (30, "f30:c0"), 8: (38, "f38:c0"), 11: (39, "f39:c2"),
    13: (33, "f33:c0"), 14: (35, "f35:c0"), 15: (39, "f39:c0"), 16: (34, "f34:c0"),
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    sys.path.insert(0, str(SOURCE))
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP

    gt = {item["case"]: item for item in load(OUT / "POST_RELEASE_BALL_GT_V1.json")["cases"]}
    model = TAPNextPP.from_checkpoint(CHECKPOINT, device="cpu", input_resolution=256)
    results = []
    overlay_dir = OUT / "tapnextpp_post_release_oracle"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    for case in sorted(gt):
        x1 = load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X1.json")
        pools = {
            int(row["frame_index"]): {candidate["observation_id"]: candidate for candidate in row.get("candidates") or []}
            for row in x1.get("diagnostics") or []
        }
        anchor_frame, anchor_id = ANCHORS[case]
        anchor = pools[anchor_frame][anchor_id]
        end = max(item["frame"] for item in gt[case]["frames"])
        gt_by_frame = {item["frame"]: item for item in gt[case]["frames"]}
        labelled_sizes = [
            float(pools[row["frame"]][row["matched_candidate_id"]].get("short_side_px") or 0)
            for row in gt[case]["frames"] if row["matched_candidate_id"]
        ]
        reference_diameter = float(np.median(labelled_sizes))
        match_radius = max(12.0, 1.5 * reference_diameter)
        state = None
        frames = []
        tiles = []
        print(f"CASE {case:02d}: {anchor_frame}->{end}", flush=True)
        for frame in range(anchor_frame, end + 1):
            image = cv2.imread(str(FIRST / f"CASE_{case:02d}" / "frames" / f"frame_{frame:06d}.jpg"))
            if image is None:
                raise FileNotFoundError(frame)
            query = np.asarray([[anchor["center_x_px"], anchor["center_y_px"]]], dtype=np.float32) if state is None else None
            points, visible, state = model.track_frame(image, query, state)
            xy = points[0].astype(float).tolist()
            row = gt_by_frame.get(frame)
            entry = {"frame": frame, "tracked_xy": xy, "visible": bool(visible[0])}
            if row:
                distance = math.hypot(xy[0] - row["center_xy"][0], xy[1] - row["center_xy"][1])
                entry.update({
                    "gt_xy": row["center_xy"], "gt_candidate_status": row["candidate_status"],
                    "distance_to_true_ball_px": round(distance, 4),
                    "identity_survives": bool(visible[0]) and distance <= match_radius,
                })
                cv2.circle(image, tuple(np.round(row["center_xy"]).astype(int)), 10, (255, 0, 0), 2)
                cv2.circle(image, tuple(np.round(xy).astype(int)), 6, (0, 255, 0) if visible[0] else (0, 0, 255), 2)
                cv2.putText(image, f"f{frame} dist={distance:.1f}px", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(cv2.resize(image, (480, 270)))
            frames.append(entry)
        labelled = [row for row in frames if "identity_survives" in row]
        first_failure = next((row["frame"] for row in labelled if not row["identity_survives"]), None)
        results.append({
            "case": case, "source": gt[case]["source"],
            "anchor": {"frame": anchor_frame, "candidate_id": anchor_id,
                       "xy": [anchor["center_x_px"], anchor["center_y_px"]]},
            "human_release_frame": gt[case]["human_release_frame"],
            "reference_ball_diameter_px": round(reference_diameter, 4), "match_radius_px": round(match_radius, 4),
            "frames": frames,
            "summary": {
                "release_survives": labelled[0]["identity_survives"],
                "release_plus2_survives": labelled[2]["identity_survives"],
                "release_plus3_survives": labelled[3]["identity_survives"],
                "release_plus5_survives": labelled[5]["identity_survives"],
                "survival_count": sum(row["identity_survives"] for row in labelled),
                "first_drift_or_lost_frame": first_failure,
            },
        })
        cv2.imwrite(str(overlay_dir / f"CASE_{case:02d}.jpg"), cv2.vconcat([cv2.hconcat(tiles[:3]), cv2.hconcat(tiles[3:])]))

    payload = {
        "schema_version": "P_EYE_RECOVERY_V2_TAPNEXTPP_POST_RELEASE_ORACLE_V1",
        "device": "cpu", "checkpoint": str(CHECKPOINT),
        "gt": str(OUT / "POST_RELEASE_BALL_GT_V1.json"),
        "metric": "visible and Euclidean distance <= max(12px, 1.5x median labelled ball diameter)",
        "cases": results,
        "aggregate": {
            "oracle_initialization_success": f"{len(results)}/8",
            "release_survival": f"{sum(r['summary']['release_survives'] for r in results)}/8",
            "release_plus2_survival": f"{sum(r['summary']['release_plus2_survives'] for r in results)}/8",
            "early_flight_plus3_survival": f"{sum(r['summary']['release_plus3_survives'] for r in results)}/8",
            "release_plus5_survival": f"{sum(r['summary']['release_plus5_survives'] for r in results)}/8",
        },
    }
    (OUT / "TAPNEXTPP_POST_RELEASE_ORACLE_V1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["aggregate"], indent=2))


if __name__ == "__main__":
    main()
