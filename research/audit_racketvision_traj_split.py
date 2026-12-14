"""Audit sequence leakage in released RacketVision trajectory PKL files."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


class BallTrajectoryDataset:
    """Compatibility shell for PKLs created with the builder run as __main__."""

    def __init__(self, samples=None, **kwargs):
        self.samples = samples or []


def sample_key(sample: dict) -> tuple[str, str, str]:
    return str(sample["sport"]), str(sample["match"]), str(sample["sequence"])


def ball_window(sample: dict) -> np.ndarray:
    return np.concatenate((np.asarray(sample["history"]), np.asarray(sample["future"])), axis=0)


def payload_hash(sample: dict) -> str:
    digest = hashlib.sha256()
    for name in ("history", "future", "history_rkt", "future_rkt"):
        digest.update(np.ascontiguousarray(sample[name]).tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.input.open("rb") as handle:
        released = pickle.load(handle)
    train = released["train_samples"]
    test = released["test_samples"]
    history = int(released["metadata"]["history_len"])
    future = int(released["metadata"]["future_len"])
    span = history + future

    starts = defaultdict(list)
    train_by_key = defaultdict(list)
    train_hashes = set()
    for sample in train:
        starts[sample_key(sample)].append(int(sample["start_frame"]))
        train_by_key[sample_key(sample)].append(sample)
        train_hashes.add(payload_hash(sample))
    for values in starts.values():
        values.sort()

    test_same_sequence = 0
    test_overlapping_window = 0
    test_exact_same_start = 0
    test_exact_payload_duplicate = 0
    test_verified_shift_overlap = 0
    nearest_distances = []
    for sample in test:
        test_exact_payload_duplicate += int(payload_hash(sample) in train_hashes)
        key = sample_key(sample)
        if key not in starts:
            continue
        test_same_sequence += 1
        start = int(sample["start_frame"])
        distances = np.abs(np.asarray(starts[key], dtype=int) - start)
        nearest = int(distances.min())
        nearest_distances.append(nearest)
        test_exact_same_start += int(nearest == 0)
        test_overlapping_window += int(nearest < span)
        current = ball_window(sample)
        verified = False
        for candidate in train_by_key[key]:
            delta = int(candidate["start_frame"]) - start
            if delta == 1 and np.array_equal(current[1:], ball_window(candidate)[:-1]):
                verified = True
                break
            if delta == -1 and np.array_equal(current[:-1], ball_window(candidate)[1:]):
                verified = True
                break
        test_verified_shift_overlap += int(verified)

    train_keys = set(starts)
    test_keys = {sample_key(sample) for sample in test}
    result = {
        "input": str(args.input),
        "released_metadata": released["metadata"],
        "split_mechanism_in_official_builder": "train_test_split(all_overlapping_sliding_windows, test_size=0.2, random_state=42, shuffle=True)",
        "train_samples": len(train),
        "test_samples": len(test),
        "train_sequence_keys": len(train_keys),
        "test_sequence_keys": len(test_keys),
        "sequence_keys_in_both": len(train_keys & test_keys),
        "test_samples_with_train_same_sequence": test_same_sequence,
        "test_samples_with_overlapping_train_window": test_overlapping_window,
        "test_samples_with_exact_same_start_key": test_exact_same_start,
        "test_samples_with_exact_payload_duplicate": test_exact_payload_duplicate,
        "test_samples_with_verified_24_of_25_ball_frames_shared_with_train": test_verified_shift_overlap,
        "overlap_definition": f"same sport/match/sequence and abs(start difference) < {span}",
        "nearest_train_start_distance_frames": {
            "min": int(np.min(nearest_distances)) if nearest_distances else None,
            "median": float(np.median(nearest_distances)) if nearest_distances else None,
            "p95": float(np.quantile(nearest_distances, 0.95)) if nearest_distances else None,
            "max": int(np.max(nearest_distances)) if nearest_distances else None,
        },
        "warning": "The builder resets start_frame inside each contiguous visible run while reusing the round name as sequence, so exact key collisions can also represent different runs; overlap counts based on key/start are therefore a lower-fidelity diagnostic than preserving absolute frame ids.",
    }
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
