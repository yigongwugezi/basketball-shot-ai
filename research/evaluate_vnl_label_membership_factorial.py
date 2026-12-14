"""Exploratory 2x2 VNL training-set ablation; see VNL_LABEL_MEMBERSHIP_FACTORIAL_FREEZE_2026-09-27.md."""

import hashlib
import json
from collections import Counter

import numpy as np

from evaluate_vnl_common_frame_labels import ROOT, fit, load_events, score


def main():
    feature_file = ROOT / "vnl_event_frame_resnet18_features_2026-09-27.npz"
    with np.load(feature_file) as raw:
        features = dict(zip(raw["keys"].tolist(), raw["features"]))
    csv = load_events("csv_train", features)
    released = load_events("train", features)
    test_sets = {name: load_events(name, features) for name in ("val", "test")}
    common = csv.keys() & released.keys()
    extra = {"csv": csv.keys() - common, "json": released.keys() - common}
    data = {"csv": csv, "json": released}
    match = lambda key: key[0].split("/")[0]
    output = {
        "protocol": "VNL_LABEL_MEMBERSHIP_FACTORIAL_FREEZE_2026-09-27.md",
        "feature_sha256": hashlib.sha256(feature_file.read_bytes()).hexdigest(),
        "common": len(common),
        "csv_only": len(extra["csv"]),
        "json_only": len(extra["json"]),
        "cells": {},
    }
    for member_version in ("csv", "json"):
        keys = list(data[member_version])
        assert set(keys) == common | extra[member_version]
        for common_label_version in ("csv", "json"):
            cell = f"common_{common_label_version}__extras_{member_version}"
            joined = {key: data[common_label_version][key] if key in common else data[member_version][key] for key in keys}
            model = fit(keys, joined)
            row = {
                "n_train": len(keys),
                "train_class_counts": dict(Counter(joined[key][0] for key in keys)),
                "official": {split: score(model, sorted(test), test) for split, test in test_sets.items()},
                "leave_one_match_out": {},
            }
            for held in sorted({match(key) for key in csv}):
                train_keys = [key for key in keys if match(key) != held]
                eval_keys = [key for key in csv if match(key) == held]
                row["leave_one_match_out"][held] = score(fit(train_keys, joined), eval_keys, csv)
            output["cells"][cell] = row
            print(cell, len(keys), {split: row["official"][split]["accuracy"] for split in ("val", "test")}, flush=True)
    previous = json.loads((ROOT / "vnl_event_frame_label_version_pilot_2026-09-27.json").read_text(encoding="utf-8"))
    output["historical_corner_comparison"] = {}
    for name, previous_name in (("common_csv__extras_csv", "csv_train"), ("common_json__extras_json", "train")):
        assert output["cells"][name]["n_train"] == previous["models"][previous_name]["train_events"]
        assert output["cells"][name]["train_class_counts"] == previous["models"][previous_name]["train_class_counts"]
        output["historical_corner_comparison"][name] = {}
        for split in ("val", "test"):
            output["historical_corner_comparison"][name][split] = {
                metric: {
                    "same_run": output["cells"][name]["official"][split][metric],
                    "historical_saved": previous["models"][previous_name][split][metric],
                }
                for metric in ("accuracy", "macro_f1")
            }
    out = ROOT / "vnl_label_membership_factorial_2026-09-27.json"
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print("corner train membership/class counts checked; saved", out)


if __name__ == "__main__":
    main()
