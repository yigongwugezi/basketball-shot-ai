"""Evaluate the already frozen DARK-style baseline on five reserved train matches."""

from pathlib import Path

import probe_balltrack_dark_decode as probe


probe.NAMES = ("match17_002", "match18_001", "match19_001", "match20_001", "match21_002")
probe.OUTPUT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe/balltrack_dark_holdout.json")

if __name__ == "__main__":
    probe.main()
