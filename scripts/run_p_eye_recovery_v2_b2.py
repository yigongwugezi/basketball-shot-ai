"""TAPNext++ oracle smoke; experimental and never modifies frozen outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch  # Must precede sklearn on this Windows host.
import cv2
import numpy as np

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
OUT = DATA / "P_EYE_RECOVERY_V2"
SOURCE = Path(r"local/data/tools/reference_benchmark/tapnet")
CHECKPOINT = Path(r"local/data/models/tapnextpp/tapnextpp_ckpt.pt")


def main():
    rows = json.loads((OUT / "candidate_level_dataset.json").read_text(encoding="utf-8"))
    anchor = next(row for row in rows if row["case"] == 7 and row["label"] == "BALL_CONFIRMED")
    start, end = anchor["frame"], anchor["frame"] + 3
    result = {"case": 7, "anchor": {"frame": start, "xy": anchor["center"], "candidate_id": anchor["candidate_id"], "label": "BALL_CONFIRMED"}, "frames": [], "status": "NOT_RUN"}
    try:
        sys.path.insert(0, str(SOURCE))
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        model = TAPNextPP.from_checkpoint(CHECKPOINT, device="cpu", input_resolution=256)
        state = None
        for frame_index in range(start, end + 1):
            path = DATA / "P_EYE_FIRST_PASS_V1" / "CASE_07" / "frames" / f"frame_{frame_index:06d}.jpg"
            frame = cv2.imread(str(path))
            if frame is None:
                raise FileNotFoundError(path)
            positions, visible, state = model.track_frame(frame, np.asarray([anchor["center"]], dtype=np.float32) if state is None else None, state)
            xy = positions[0].astype(float).tolist()
            result["frames"].append({"frame": frame_index, "tracked_xy": xy, "visible": bool(visible[0])})
            cv2.circle(frame, tuple(np.round(xy).astype(int)), 6, (0, 255, 0) if visible[0] else (0, 0, 255), 2)
            cv2.imwrite(str(OUT / f"tapnextpp_smoke_case07_frame_{frame_index:06d}.jpg"), frame)
        result["status"] = "COMPLETED"
    except Exception as error:
        result["status"] = "BLOCKED"
        result["error"] = f"{type(error).__name__}: {error}"
    (OUT / "tapnextpp_smoke_case07.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
