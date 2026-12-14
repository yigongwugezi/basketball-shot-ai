"""Frozen table-tennis-selected decoder on public badminton and tennis clips."""

from pathlib import Path

import probe_balltrack_dark_decode as probe


SOURCE = Path(r"local/data/public_data/downloads/racketvision_balltrack_val")
OUTPUT = Path(r"local/research/BLURBALL_OFFICIAL_20261005")
SPORTS = {
    "badminton": ("match144_000", "match151_000", "match153_000", "match154_000", "match173_000"),
    "tennis": ("match17_000", "match142_000", "match158_000", "match163_000", "match170_000"),
}


def main():
    for sport, names in SPORTS.items():
        probe.ROOT = SOURCE / sport
        probe.NAMES = names
        probe.OUTPUT = OUTPUT / f"racketvision_{sport}_dark_fixed_val.json"
        probe.main()


if __name__ == "__main__":
    main()
