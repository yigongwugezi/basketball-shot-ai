"""Compare low-resolution and source-resolution median construction on two public clips."""

from pathlib import Path

import probe_balltrack_dark_decode as probe


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
probe.NAMES = ("match2_002", "match10_000")

if __name__ == "__main__":
    for mode in ("fullres",):
        probe.MEDIAN_MODE = mode
        probe.OUTPUT = ROOT / f"balltrack_median_contract_{mode}.json"
        probe.main()
