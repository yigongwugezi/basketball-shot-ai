"""Run unchanged published BallTrack and frozen decoders on five unseen test matches."""

from pathlib import Path

import probe_balltrack_dark_decode as probe


probe.NAMES = ("match1_000", "match10_000", "match11_000", "match12_000", "match13_000")
probe.OUTPUT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe/balltrack_dark_official_test.json")

if __name__ == "__main__":
    probe.main()
