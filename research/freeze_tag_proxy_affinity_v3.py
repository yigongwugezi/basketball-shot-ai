"""Freeze the untouched TAG V3 proxy-affinity confirmation set from GT metadata only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "tag_valid_hardness_audit_2026-09-22.json"
PRIOR = (
    ROOT / "claimtrack_tag_minimal_v1_selection.json",
    ROOT / "claimtrack_tag_hard_v2_selection.json",
)
OUTPUT = ROOT / "tag_proxy_affinity_fresh_v3_selection.json"


def main() -> None:
    audit_bytes = AUDIT.read_bytes()
    audit = json.loads(audit_bytes)
    used: set[str] = set()
    for path in PRIOR:
        selection = json.loads(path.read_text(encoding="utf-8"))
        for split in selection["selected"].values():
            used.update(item["video_id"] for item in split)

    selected = []
    for video_id, row in audit["videos"].items():
        if (
            video_id not in used
            and row["frames"] <= 500
            and row["median_area_fraction"] <= 0.01
            and row["empty_mask_fraction"] == 0
            and row["trajectory0_visible_fraction"] == 1
        ):
            selected.append({"video_id": video_id, **row})
    selected.sort(key=lambda row: (row["source"], row["median_area_fraction"], row["video_id"]))

    payload = {
        "protocol": "TAG_PROXY_AFFINITY_FRESH_V3",
        "frozen_before_model_outputs": "2026-09-22",
        "role": "sealed confirmation test only; no V3 video may be used for training, threshold selection, architecture choice, or early stopping",
        "dataset": "MCG-NJU/Tracking-Any-Granularity validation split",
        "selection": (
            "From the official GT-only hardness audit, exclude every V1/V2 video; include every remaining "
            "video with <=500 frames, median foreground area <=1% of frame, no empty GT masks, and "
            "trajectory-0 visible on 100% of frames. Sort by source, median area, video id. No pixels or "
            "SAM2++ outputs were inspected to choose these videos."
        ),
        "hardness_audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "prior_selection_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in PRIOR
        },
        "decision_gate": {
            "source_affinity": "For each proxy reference, its own-source model ranks first in at least 2/3 fixed seeds.",
            "human_mismatch": "At least one proxy winner differs from the human-point winner in at least 2/3 seeds.",
            "material_regret": "Selecting by at least one proxy incurs >=10% mean relative human ADE regret versus the human-selected model.",
            "reject": "Reject the generalization claim if either human_mismatch or material_regret fails."
        },
        "training_freeze": {
            "data": "V1+V2 train and calibration videos only; exclude both prior test splits and all V3 videos",
            "models": "one identical 2-layer LSTM per mask/box/point source",
            "epochs": 30,
            "seeds": [42, 7, 123],
            "windows": "20 observed frames predict the next 5; require identical common proxy availability",
            "evaluation": "same V3 windows for every model; require all three proxies plus human trajectory-0 for all 25 frames; report video-macro ADE in pixels"
        },
        "selected": {"test": selected},
        "counts": {
            "videos": len(selected),
            "frames": sum(row["frames"] for row in selected),
            "sources": sorted({row["source"] for row in selected}),
        },
    }
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite frozen selection: {OUTPUT}")
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)
    print(json.dumps(payload["counts"], indent=2))


if __name__ == "__main__":
    main()
