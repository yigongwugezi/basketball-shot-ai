"""Join sampled author trajectory PKL ball windows to released dense proxy CSVs."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


class BallTrajectoryDataset:
    """Compatibility shell for author PKLs serialized by their builder as __main__."""

    def __init__(self, samples=None, **_):
        self.samples = samples or []


BASE = Path(r"local/data/public_data/downloads/racketvision_traj_audit")
OUT = Path(__file__).with_name("racketvision_pkl_proxy_lineage_2026-09-24.json")
SCALE = np.array([1920.0, 1080.0], dtype=np.float32)


def main():
    rows = []
    for sport in ("tabletennis", "tennis"):
        path = BASE / "data_traj" / f"ball_racket_{sport}_h20_f5.pkl"
        with path.open("rb") as stream:
            released = pickle.load(stream)
        for split in ("train", "test"):
            for ordinal, sample in enumerate(released[f"{split}_samples"][:10]):
                csv_path = BASE / "raw_protocol" / sport / "interp_ball" / str(sample["match"]) / str(sample["sequence"]) / "results.csv"
                track = pd.read_csv(csv_path)
                xy = track[["X", "Y"]].to_numpy(np.float32) / SCALE
                window = np.concatenate((sample["history"], sample["future"]), axis=0)
                assert window.shape == (25, 2)
                matches = [start for start in range(len(xy) - 24)
                           if np.allclose(window, xy[start:start + 25], rtol=0, atol=1e-7)]
                rows.append({"sport": sport, "split": split, "ordinal": ordinal,
                             "match": str(sample["match"]), "sequence": str(sample["sequence"]),
                             "local_start_frame": int(sample["start_frame"]),
                             "absolute_csv_starts": matches})
    result = {"protocol": "racketvision_pkl_proxy_lineage_freeze_2026-09-24.json",
              "samples": rows, "sample_count": len(rows),
              "at_least_one_match": sum(bool(row["absolute_csv_starts"]) for row in rows),
              "unique_match": sum(len(row["absolute_csv_starts"]) == 1 for row in rows)}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("sample_count", "at_least_one_match", "unique_match")}, indent=2))


if __name__ == "__main__":
    main()
