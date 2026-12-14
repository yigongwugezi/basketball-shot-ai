"""Freeze an ITTO-MOSE cross-tracker pilot from human annotation metadata only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ANNOTATIONS = Path(r"local/data/public_data/ITTO_hf/mose/annotations")
OUTPUT = Path(__file__).resolve().parent / "itto_mose_proxy_affinity_v1_selection.json"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    eligible = []
    annotation_hashes = {}
    for directory in sorted(path for path in ANNOTATIONS.iterdir() if path.is_dir()):
        video_id = directory.name
        gradient_path = directory / f"{video_id}_gradient.npy"
        random_path = directory / f"{video_id}_random.npy"
        if not gradient_path.exists() or not random_path.exists():
            continue
        gradient = np.load(gradient_path, mmap_mode="r")
        random = np.load(random_path, mmap_mode="r")
        if gradient.shape[1] != random.shape[1]:
            raise RuntimeError(f"length mismatch: {video_id}")
        frames = int(gradient.shape[1])
        foreground_tracks = int(gradient.shape[0] + random.shape[0])
        # Long enough for multiple 20->5 windows, but small enough for a fair
        # two-tracker pilot on one 8 GB GPU. Background tracks are excluded.
        if frames >= 80 and foreground_tracks >= 20:
            files = sorted(directory.glob("*.npy"))
            annotation_hashes[video_id] = {path.name: file_sha256(path) for path in files}
            eligible.append(
                {
                    "video_id": video_id,
                    "frames": frames,
                    "gradient_tracks": int(gradient.shape[0]),
                    "random_tracks": int(random.shape[0]),
                    "foreground_tracks": foreground_tracks,
                    "selection_hash": hashlib.sha256(
                        f"itto-mose-proxy-affinity-v1|{video_id}".encode()
                    ).hexdigest(),
                }
            )
    eligible.sort(key=lambda row: row["selection_hash"])
    selected = eligible[:16]
    if len(selected) != 16:
        raise RuntimeError(f"only {len(selected)} eligible videos")
    payload = {
        "protocol": "ITTO_MOSE_PROXY_AFFINITY_V1",
        "frozen_before_tracker_outputs": "2026-09-22",
        "dataset": "ITTO MOSE component, official human-refined point trajectories",
        "selection": (
            "Use GT metadata only. Eligible videos have >=80 frames and >=20 foreground "
            "gradient+random tracks. Exclude background tracks. Sort by SHA256 of "
            "itto-mose-proxy-affinity-v1|video_id; first 8 train, next 8 sealed test."
        ),
        "dataset_revision_observed": "826426185665a9119edbe406af6eccd70b9eeb1a",
        "official_itto_code_commit": "110ec67599115931ca79bc2294e1216db4e595bf",
        "cotracker_code_commit": "82e02e8029753ad4ef13cf06be7f4fc5facdda4d",
        "tapnet_code_commit": "730cda1c730877cfedbe01bf87fb1cadb78a565d",
        "models": {
            "cotracker3_offline": {
                "checkpoint": "scaled_offline.pth",
                "sha256": file_sha256(Path(r"local/data/public_data/official_baselines/co-tracker/checkpoints/scaled_offline.pth")),
            },
            "tapir": {
                "checkpoint": "tapir_checkpoint_panning.pt",
                "sha256": file_sha256(Path(r"local/data/public_data/official_baselines/tapnet/checkpoints/tapir_checkpoint_panning.pt")),
            },
        },
        "training_freeze": {
            "predictor": "identical 2-layer LSTM for each tracker source",
            "epochs": 30,
            "seeds": [42, 7, 123],
            "window": "20 visible proxy frames predict next 5; identical common windows across trackers; human visibility required only for sealed scoring",
            "coordinate_system": "all proxy and human coordinates mapped to 256x256 before training/scoring",
        },
        "decision_gate": {
            "source_affinity": "Each tracker proxy selects its same-source predictor in at least 2/3 seeds.",
            "human_mismatch": "At least one proxy winner differs from the human winner in at least 2/3 seeds.",
            "material_regret": "At least one proxy selection incurs >=10% mean human ADE regret.",
            "reject": "Reject cross-family affinity if source_affinity fails; do not redefine tracker families after results.",
        },
        "selected": {"train": selected[:8], "test": selected[8:]},
        "annotation_sha256": {row["video_id"]: annotation_hashes[row["video_id"]] for row in selected},
    }
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite frozen selection: {OUTPUT}")
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)
    print(json.dumps(payload["selected"], indent=2))


if __name__ == "__main__":
    main()
