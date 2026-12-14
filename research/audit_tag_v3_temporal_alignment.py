"""Check TAG proxy timestamps against official human points on frozen V3 videos."""

import argparse
import json
from pathlib import Path

import numpy as np


def proxy_xy(row, source):
    if source == "point":
        return row.get("predicted_point_xy")
    box = row.get("predicted_mask_box_xyxy" if source == "mask" else "predicted_box_xyxy")
    return None if box is None else [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    ids = [str(row["video_id"]) for row in json.loads(a.selection.read_text())["selected"]["test"]]
    shifts = (-2, -1, 0, 1, 2)
    out = {"protocol": "tag_v3_temporal_alignment_freeze_2026-09-24.json", "videos": {}, "summary": {}}
    for uid in ids:
        points = np.load(a.root / "Points" / f"{uid}.npz")
        xy, vis = points["trajs_2d"][:, 0], points["visibs"][:, 0].astype(bool)
        entry = {}
        for source in ("mask", "box", "point"):
            path = a.root / "probe" / f"{uid}_{source}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(rows) == len(xy) and all(row["frame_idx"] == i for i, row in enumerate(rows)), uid
            proxy = [proxy_xy(row, source) for row in rows]
            frames = [i for i in range(2, len(xy)-2) if vis[i] and all(proxy[i+s] is not None for s in shifts)]
            error = {str(s): float(np.mean([np.linalg.norm(np.asarray(proxy[i+s])-xy[i]) for i in frames])) for s in shifts}
            item = {"common_visible_frames": len(frames), "mean_error_px_by_proxy_row_shift": error,
                    "best_shift": min(shifts, key=lambda s: error[str(s)])}
            if source == "point":
                stated = [rows[i]["point_error_px"] for i in frames if rows[i].get("point_error_px") is not None]
                actual = [np.linalg.norm(np.asarray(proxy[i])-xy[i]) for i in frames if rows[i].get("point_error_px") is not None]
                item["recorded_same_frame_error_max_abs_diff_px"] = float(np.max(np.abs(np.asarray(stated)-actual))) if stated else None
            entry[source] = item
        out["videos"][uid] = entry
    for source in ("mask", "box", "point"):
        vals = [v[source] for v in out["videos"].values()]
        out["summary"][source] = {"videos": len(vals), "total_common_visible_frames": sum(v["common_visible_frames"] for v in vals),
                                   "video_macro_mean_error_px_by_shift": {str(s): float(np.mean([v["mean_error_px_by_proxy_row_shift"][str(s)] for v in vals])) for s in shifts},
                                   "best_shift_counts": {str(s): sum(v["best_shift"] == s for v in vals) for s in shifts}}
    a.output.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
