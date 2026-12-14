"""Match-paired bootstrap of released-checkpoint temporal evaluation error."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    raw = json.loads(a.input.read_text())
    result = {"protocol": ("racketvision_official_crosslstm_tennis_uncertainty_freeze_2026-09-24.json"
                           if raw.get("sport", "tennis") == "tennis" else "racketvision_official_crosslstm_multisport_freeze_2026-09-24.json"),
              "sport": raw.get("sport", "tennis"), "methods": {}}
    for name, scores in raw["scores"].items():
        matches = scores["paired_same_human_anchor"]["per_match"]
        delta = np.asarray([row["naive_mean_px"]-row["corrected_mean_px"] for row in matches.values()])
        rng = np.random.default_rng(42)
        boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
        result["methods"][name] = {"matches": len(delta), "mean_naive_minus_corrected_px": float(delta.mean()),
                                    "bootstrap_percentile_95pct_px": [float(v) for v in np.quantile(boot, [.025, .975])],
                                    "matches_corrected_better": int((delta>0).sum()),
                                    "matches_naive_better": int((delta<0).sum())}
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
