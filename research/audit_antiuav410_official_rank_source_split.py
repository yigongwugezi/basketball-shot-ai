"""Recompute the author's per-video tracker scores on source-disjoint test clips."""

import json
from pathlib import Path


ROOT = Path(r"local/data/public_data/Anti-UAV410_official_repo")
SCORES = ROOT / "reports/AntiUAV410/test/performance.json"
MEDIA_AUDIT = Path(__file__).with_name("antiuav410_public_media_audit_2026-09-23.json")
OUTPUT = Path(__file__).with_name("antiuav410_official_rank_source_split_2026-09-23.json")


def main():
    scores = json.loads(SCORES.read_text())
    audit = json.loads(MEDIA_AUDIT.read_text())
    print(audit.keys())
    excluded = set(audit["test_filename_group_overlap_train_or_val"])
    rows = []
    for name, data in scores.items():
        videos = data["seq_wise"]
        kept = [v["success_score"] for key, v in videos.items() if key not in excluded]
        removed = [v["success_score"] for key, v in videos.items() if key in excluded]
        assert len(kept) == 108 and len(removed) == 12, (name, len(kept), len(removed))
        full = sum(v["success_score"] for v in videos.values()) / len(videos)
        assert abs(full - data["overall"]["success_score"]) < 1e-10
        rows.append({"tracker": name, "official_success": full,
                     "disjoint_success": sum(kept) / len(kept),
                     "overlap_success": sum(removed) / len(removed)})
    for key, label in [("official_success", "official_rank"),
                       ("disjoint_success", "disjoint_rank")]:
        for rank, row in enumerate(sorted(rows, key=lambda r: r[key], reverse=True), 1):
            row[label] = rank
    result = {"score_source": str(SCORES), "excluded": sorted(excluded),
              "metric": "author-released success_score, unweighted video macro mean",
              "trackers": sorted(rows, key=lambda r: r["official_rank"])}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"excluded": len(excluded), "top_official": result["trackers"][:10],
                      "largest_rank_changes": sorted(rows, key=lambda r: abs(r["official_rank"] - r["disjoint_rank"]), reverse=True)[:10]}, indent=2))


if __name__ == "__main__":
    main()
