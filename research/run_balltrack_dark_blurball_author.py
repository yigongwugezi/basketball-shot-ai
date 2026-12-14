"""Frozen DARK decoder on two public BlurBall author videos with midpoint labels."""

from pathlib import Path

import probe_balltrack_dark_decode as probe


probe.ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/blurball_dark_cross_author")
probe.NAMES = ("game22_001", "game23_001")
probe.OUTPUT = probe.ROOT / "balltrack_dark_midpoint.json"

if __name__ == "__main__":
    probe.main()
