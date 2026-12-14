"""Official frozen TAPNext++ on public ITTO-MOSE calibration videos."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from experiment_itto_reacquisition_certificate import extract_events, load_pair


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tapnet-root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--proxy-root", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--tracks-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.tapnet_root))
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP

    model = TAPNextPP.from_checkpoint(args.checkpoint, device="cuda", half_precision=True)
    args.tracks_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]["train"]
    rows = []
    for item in selection:
        video_id = item["video_id"]
        arrays = load_pair(args.proxy_root, video_id)
        out = args.tracks_dir / f"{video_id}_tapnextpp.npz"
        if out.exists():
            saved = np.load(out)
            tracks = saved["tracks_xy_256"]
            visible = saved["visible"]
        else:
            tracks = np.empty_like(arrays["human"], dtype=np.float32)
            visible = np.empty(arrays["human_visible"].shape, dtype=bool)
            state = None
            for t in range(arrays["human"].shape[1]):
                frame = cv2.imread(str(args.frames_root / video_id / f"{t:05d}.jpg"))
                if frame is None:
                    raise FileNotFoundError((video_id, t))
                frame = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                pos, vis, state = model.track_frame(
                    frame, query_points_xy=arrays["human"][:, 0].astype(np.float32) if t == 0 else None,
                    state=state,
                )
                tracks[:, t] = pos
                visible[:, t] = vis
            np.savez_compressed(out, tracks_xy_256=tracks, visible=visible, video_id=video_id)
        if tracks.shape != arrays["human"].shape:
            raise RuntimeError(f"shape mismatch {video_id}: {tracks.shape}")
        for event in extract_events(video_id, arrays):
            k, t = event["track"], event["frame"]
            error = float(np.linalg.norm(tracks[k, t] - arrays["human"][k, t]))
            rows.append({
                "video": video_id, "track": k, "frame": t, "gap": event["gap"],
                "teacher_best": min(event["errors"]["cotracker"], event["errors"]["tapir"]),
                "tapnextpp": error, "tapnextpp_visible": bool(visible[k, t]),
            })
        print(video_id, tracks.shape, len([r for r in rows if r["video"] == video_id]), flush=True)
    args.output.write_text(json.dumps({
        "protocol": "ITTO_TAPNEXTPP_PUBLIC_DEV_BASELINE_V1", "checkpoint": str(args.checkpoint),
        "events": rows,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
