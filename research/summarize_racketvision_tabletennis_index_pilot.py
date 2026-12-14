"""Pair the fixed new table-tennis frame-index predictions and retain video units."""

import json
from pathlib import Path


HERE = Path(__file__).parent
ALIGNED = HERE / "racketvision_tabletennis_index_aligned_2026-09-23.json"
CLI = HERE / "racketvision_tabletennis_index_cli_2026-09-23.json"
OUT = HERE / "racketvision_tabletennis_index_pilot_result_2026-09-23.json"


def main():
    aligned = json.loads(ALIGNED.read_text(encoding="utf-8"))
    cli = json.loads(CLI.read_text(encoding="utf-8"))
    assert len(aligned) == len(cli) == 3
    videos = []
    for a, b in zip(aligned, cli):
        assert (a["sport"], a["match"], a["rally"]) == (b["sport"], b["match"], b["rally"])
        counts = {key: 0 for key in ("visible", "invisible", "aligned_10px", "cli_10px",
                                    "aligned_rejected", "cli_rejected", "cli_fixes", "cli_breaks")}
        for x, y in zip(a["predictions"], b["predictions"]):
            assert all(x[k] == y[k] for k in ("frame", "gt_visibility", "gt_x", "gt_y"))
            if x["gt_visibility"]:
                counts["visible"] += 1
                good_a = x["error_px"] is not None and x["error_px"] <= 10
                good_b = y["error_px"] is not None and y["error_px"] <= 10
                counts["aligned_10px"] += good_a
                counts["cli_10px"] += good_b
                counts["cli_fixes"] += good_b and not good_a
                counts["cli_breaks"] += good_a and not good_b
            else:
                counts["invisible"] += 1
                counts["aligned_rejected"] += x["pred_x"] is None
                counts["cli_rejected"] += y["pred_x"] is None
        videos.append({"sport": a["sport"], "match": a["match"], "rally": a["rally"], **counts})
    total = {key: sum(v[key] for v in videos) for key in counts}
    result = {"protocol": "racketvision_tabletennis_frame_index_pilot_freeze_2026-09-23.json",
              "videos": videos, "total": total,
              "video_macro_aligned_success": sum(v["aligned_10px"] / v["visible"] for v in videos) / len(videos),
              "video_macro_cli_success": sum(v["cli_10px"] / v["visible"] for v in videos) / len(videos)}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
