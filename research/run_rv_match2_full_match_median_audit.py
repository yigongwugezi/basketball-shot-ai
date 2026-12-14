"""Score the frozen BallTrack decoders with a public full-match sampled median."""

from pathlib import Path

import probe_balltrack_dark_decode as probe


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
probe.NAMES = ("match2_002",)
probe.MEDIAN_MODE = "provided"
probe.MEDIAN_PATH = ROOT / "match2_full_match_100_jpg_median.npz"
probe.OUTPUT = ROOT / "match2_full_match_100_jpg_median_score.json"

if __name__ == "__main__":
    probe.main()
