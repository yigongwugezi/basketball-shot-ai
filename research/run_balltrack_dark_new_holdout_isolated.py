"""Run each new public holdout clip in a fresh process to avoid decoder RAM buildup."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
NAMES = ("match22_002", "match23_002", "match24_002", "match25_001", "match26_002")
OUTPUT = ROOT / "balltrack_dark_rgb_gate_new_holdout.json"


def main():
    if len(sys.argv) == 2:
        import probe_balltrack_dark_decode as probe
        name = sys.argv[1]
        assert name in NAMES
        probe.NAMES = (name,)
        probe.OUTPUT = ROOT / f"{name}_dark_new_holdout.json"
        probe.main()
        return
    report = {"protocol": "Fixed BallTrack decoders, per-clip fresh process to bound RAM", "clips": {}}
    for name in NAMES:
        subprocess.run([sys.executable, __file__, name], check=True)
        clip = json.loads((ROOT / f"{name}_dark_new_holdout.json").read_text(encoding="utf-8"))["clips"][name]
        report["clips"][name] = clip
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
