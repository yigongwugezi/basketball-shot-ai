"""Run the same fixed decoders on four additional public train prefixes."""

from pathlib import Path

import probe_balltrack_dark_decode as probe


probe.NAMES = ("match9_002", "match14_002", "match15_002", "match16_002")
probe.OUTPUT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe/balltrack_dark_decode_extra.json")

if __name__ == "__main__":
    probe.main()
