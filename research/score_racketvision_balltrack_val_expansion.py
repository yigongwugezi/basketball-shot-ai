"""Score the six prespecified official validation match clips equally by source."""

import json
import argparse
import statistics
from pathlib import Path


HERE = Path(__file__).parent
FIRST = HERE / "racketvision_balltrack_official_val_probe_2026-09-21.json"
EXPANDED = HERE / "racketvision_balltrack_official_val_expansion_2026-09-21.json"
OUT = HERE / "racketvision_balltrack_six_source_summary_2026-09-21.json"


def score(source):
    rows = source["predictions"]
    visible = [r for r in rows if r["gt_visibility"] == 1]
    invisible = [r for r in rows if r["gt_visibility"] == 0]
    errors = [r["error_px"] for r in visible if r["pred_x"] is not None]
    return {"sport": source["sport"], "match": source["match"], "rally": source["rally"],
            "labeled": len(rows), "visible": len(visible), "invisible": len(invisible),
            "detected_visible": len(errors),
            "rejected_invisible": sum(r["pred_x"] is None for r in invisible),
            "within_10px": sum(e <= 10 for e in errors),
            "mean_error_detected_px": statistics.mean(errors) if errors else None,
            "median_error_detected_px": statistics.median(errors) if errors else None,
            "max_error_detected_px": max(errors) if errors else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli-index", action="store_true")
    args = parser.parse_args()
    paths = ((HERE / "racketvision_balltrack_official_val_cli_index_2026-09-21.json",
              HERE / "racketvision_balltrack_official_val_expansion_cli_index_2026-09-21.json")
             if args.cli_index else (FIRST, EXPANDED))
    out = (HERE / "racketvision_balltrack_six_source_cli_index_summary_2026-09-21.json"
           if args.cli_index else OUT)
    raw = [s for path in paths
           for s in json.loads(path.read_text(encoding="utf-8"))]
    sources = [score(s) for s in raw]
    all_errors = [r["error_px"] for s in raw for r in s["predictions"]
                  if r["gt_visibility"] == 1 and r["error_px"] is not None]
    assert len(sources) == len({(s["sport"], s["match"]) for s in sources}) == 6
    assert sum(s["labeled"] for s in sources) == 300
    aggregate = {"sources": 6,
                 "labeled": sum(s["labeled"] for s in sources),
                 "visible": sum(s["visible"] for s in sources),
                 "detected_visible": sum(s["detected_visible"] for s in sources),
                 "invisible": sum(s["invisible"] for s in sources),
                 "rejected_invisible": sum(s["rejected_invisible"] for s in sources),
                 "within_10px": sum(s["within_10px"] for s in sources),
                 "pooled_mean_error_detected_px": statistics.mean(all_errors),
                 "pooled_median_error_detected_px": statistics.median(all_errors),
                 "source_macro_visible_detection": statistics.mean(
                     s["detected_visible"] / s["visible"] for s in sources if s["visible"]),
                 "source_macro_within_10px": statistics.mean(
                     s["within_10px"] / s["visible"] for s in sources if s["visible"]),
                 "source_macro_invisible_rejection": statistics.mean(
                     s["rejected_invisible"] / s["invisible"] for s in sources if s["invisible"]),
                 "source_macro_mean_error_detected_px": statistics.mean(
                     s["mean_error_detected_px"] for s in sources if s["mean_error_detected_px"] is not None),
                 "sources_with_invisible_labels": sum(s["invisible"] > 0 for s in sources)}
    out.write_text(json.dumps({"source_results": sources, "aggregate": aggregate}, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
