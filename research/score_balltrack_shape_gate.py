"""Select the preregistered blob-shape decoder on public train matches only."""

import json
import math
from pathlib import Path


ROOT = Path(r"local/research/BLURBALL_OFFICIAL_20261005/rv_tabletennis_train_probe")
THRESHOLDS = (1.5, 2.0, 3.0, 4.0)


def score(details, key, tolerance=4, threshold=None):
    counts = dict.fromkeys(("tp", "tn", "fp1", "fp2", "fn"), 0)
    swaps = 0
    for row in details:
        visible, x, y = row["gt"]
        point = row[key]
        if threshold is not None:
            blob = row["blob"]
            if blob and blob["ratio"] >= threshold:
                point = row["weighted"]
                swaps += point != row["dark"]
        if not visible:
            kind = "tn" if point is None else "fp2"
        elif point is None:
            kind = "fn"
        else:
            kind = "tp" if math.dist(point, (x, y)) < tolerance else "fp1"
        counts[kind] += 1
    tp = counts["tp"]
    denom = 2 * tp + counts["fp1"] + counts["fp2"] + counts["fn"]
    return {"counts": counts, "f1": 2 * tp / denom if denom else 0, "swaps": swaps}


def main():
    clips = {}
    for filename in ("balltrack_dark_decode.json", "balltrack_dark_decode_extra.json"):
        clips.update(json.loads((ROOT / filename).read_text(encoding="utf-8"))["clips"])
    assert len(clips) == 10 and all(all("blob" in row for row in clip["details"]) for clip in clips.values())
    methods = {"official": ("official", None), "weighted": ("weighted", None), "dark": ("dark", None)}
    methods.update({f"shape_{r:g}": ("dark", r) for r in THRESHOLDS})
    results = {name: {method: {f"{tol}px": score(clip["details"], key, tol, r)
                               for tol in (4, 8)}
                      for method, (key, r) in methods.items()}
               for name, clip in sorted(clips.items())}
    macro = {method: sum(results[name][method]["4px"]["f1"] for name in results) / len(results)
             for method in methods}
    dark = macro["dark"]
    viable = [r for r in THRESHOLDS if macro[f"shape_{r:g}"] > dark + 1e-12]
    chosen = max(viable, key=lambda r: (macro[f"shape_{r:g}"],
                                        -sum(results[name][f"shape_{r:g}"]["4px"]["swaps"] for name in results), r)) if viable else None
    report = {"protocol": "10 public train match prefixes; mean match F1 at strict <4px; choose fixed shape threshold only if strictly above DARK; tie fewer swaps then larger threshold; 8px diagnostic",
              "thresholds": THRESHOLDS, "per_match": results, "macro_f1": macro,
              "frozen_method": f"shape_{chosen:g}" if chosen is not None else "dark"}
    output = ROOT / "balltrack_shape_gate_dev.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"macro_f1": macro, "frozen_method": report["frozen_method"]}, indent=2))
    print(output)


if __name__ == "__main__":
    main()
