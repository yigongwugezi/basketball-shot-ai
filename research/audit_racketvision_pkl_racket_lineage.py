"""Compare two released trajectory PKL racket windows to public merged racket JSON."""

import hashlib
import json
import pickle
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from audit_racketvision import BASE as URL_BASE


class BallTrajectoryDataset:
    def __init__(self, samples=None, **_):
        self.samples = samples or []


BASE = Path(r"local/data/public_data/downloads/racketvision_traj_audit")
OUT = Path(__file__).with_name("racketvision_pkl_racket_lineage_2026-09-24.json")


def first_racket(frame):
    result = np.zeros(10, dtype=np.float32)
    if frame and frame[0].get("keypoints"):
        for i, point in enumerate(frame[0]["keypoints"][:5]):
            result[2 * i] = point[0] / 1920
            result[2 * i + 1] = point[1] / 1080
    return result


def main():
    freeze = json.loads(OUT.with_name("racketvision_pkl_racket_lineage_freeze_2026-09-24.json").read_text())
    results = []
    for key, start in zip(freeze["keys"], freeze["ball_window_absolute_starts"]):
        sport, match, rally = key.split("/")
        with (BASE / "data_traj" / f"ball_racket_{sport}_h20_f5.pkl").open("rb") as stream:
            sample = pickle.load(stream)["train_samples"][0]
        assert (sample["sport"], sample["match"], sample["sequence"]) == (sport, match, rally)
        relative = f"{sport}/merged_racket/{match}/{rally}/result.json"
        path = BASE / "sampled_merged_racket" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with urlopen(URL_BASE + relative, timeout=120) as response:
                path.write_bytes(response.read())
        source = json.loads(path.read_text(encoding="utf-8"))
        expected = np.stack([first_racket(frame) for frame in source[start:start + 25]])
        actual = np.concatenate((sample["history_rkt"], sample["future_rkt"]), axis=0)
        assert expected.shape == actual.shape == (25, 10)
        results.append({"key": key, "absolute_start": start, "source_frames": len(source),
                        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "all_25_rows_equal": bool(np.allclose(expected, actual, rtol=0, atol=1e-7)),
                        "max_abs_normalized_difference": float(np.max(np.abs(expected - actual)))})
    OUT.write_text(json.dumps({"protocol": freeze["status"], "results": results}, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
