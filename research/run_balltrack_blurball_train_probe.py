"""Run the frozen two-model diagnostic on six public training clips."""

import shutil
from pathlib import Path

import probe_balltrack_blurball_oracle as probe


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
NAMES = ("match2_002", "match3_001", "match4_002", "match5_002", "match7_001", "match8_002")


def main():
    for name in NAMES:
        shutil.copyfile(ROOT / f"{name}_blurball_eval.json", ROOT / f"racketvision_{name}_eval_step3.json")
    probe.SOURCE = ROOT
    probe.BLUR = ROOT
    probe.OUTPUT = ROOT / "balltrack_blurball_train_oracle.json"
    probe.NAMES = NAMES
    probe.main()


if __name__ == "__main__":
    main()
