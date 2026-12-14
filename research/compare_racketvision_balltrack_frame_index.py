"""Pair the six fixed validation sources under two four-frame alignments."""

import json
import statistics
from pathlib import Path


HERE = Path(__file__).parent
TRAIN_ALIGNED = ("racketvision_balltrack_official_val_probe_2026-09-21.json",
                 "racketvision_balltrack_official_val_expansion_2026-09-21.json")
CLI_INDEX = ("racketvision_balltrack_official_val_cli_index_2026-09-21.json",
             "racketvision_balltrack_official_val_expansion_cli_index_2026-09-21.json")
OUT = HERE / "racketvision_balltrack_frame_index_paired_2026-09-21.json"


def read(names):
    return {(s["sport"], s["match"], s["rally"]): s["predictions"]
            for name in names for s in json.loads((HERE / name).read_text(encoding="utf-8"))}


def score_pair(a, b):
    assert len(a) == len(b) == 50
    counts = {k: 0 for k in ("visible", "invisible", "aligned_detected", "cli_detected",
                             "aligned_10px", "cli_10px", "aligned_rejected", "cli_rejected",
                             "cli_fixes_10px", "cli_breaks_10px", "cli_fixes_rejection",
                             "cli_breaks_rejection")}
    for left, right in zip(a, b):
        assert all(left[k] == right[k] for k in ("frame", "gt_visibility", "gt_x", "gt_y"))
        if left["gt_visibility"] == 1:
            counts["visible"] += 1
            counts["aligned_detected"] += left["pred_x"] is not None
            counts["cli_detected"] += right["pred_x"] is not None
            good_left = left["error_px"] is not None and left["error_px"] <= 10
            good_right = right["error_px"] is not None and right["error_px"] <= 10
            counts["aligned_10px"] += good_left
            counts["cli_10px"] += good_right
            counts["cli_fixes_10px"] += good_right and not good_left
            counts["cli_breaks_10px"] += good_left and not good_right
        else:
            counts["invisible"] += 1
            good_left = left["pred_x"] is None
            good_right = right["pred_x"] is None
            counts["aligned_rejected"] += good_left
            counts["cli_rejected"] += good_right
            counts["cli_fixes_rejection"] += good_right and not good_left
            counts["cli_breaks_rejection"] += good_left and not good_right
    return counts


def main():
    aligned, cli = read(TRAIN_ALIGNED), read(CLI_INDEX)
    assert aligned.keys() == cli.keys() and len(aligned) == 6
    sources = [{"sport": key[0], "match": key[1], "rally": key[2],
                **score_pair(aligned[key], cli[key])} for key in sorted(aligned)]
    total = {k: sum(s[k] for s in sources) for k in sources[0] if k not in ("sport", "match", "rally")}
    assert total["visible"] == 255 and total["invisible"] == 45
    macro = {"delta_visible_detection": statistics.mean(
                 (s["cli_detected"] - s["aligned_detected"]) / s["visible"] for s in sources),
             "delta_10px_success": statistics.mean(
                 (s["cli_10px"] - s["aligned_10px"]) / s["visible"] for s in sources),
             "delta_invisible_rejection": statistics.mean(
                 (s["cli_rejected"] - s["aligned_rejected"]) / s["invisible"]
                 for s in sources if s["invisible"])}
    OUT.write_text(json.dumps({"sources": sources, "total": total, "source_macro_delta": macro},
                              indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total": total, "source_macro_delta": macro}, indent=2))


if __name__ == "__main__":
    main()
