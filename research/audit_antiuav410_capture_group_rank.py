"""Exploratory source-balanced ranking of author-released Anti-UAV410 scores."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(r"local/data/public_data/Anti-UAV410_official_repo")
SCORES = ROOT / "reports/AntiUAV410/test/performance.json"
AUDIT = Path(__file__).with_name("antiuav410_public_media_audit_2026-09-23.json")
OUT = Path(__file__).with_name("antiuav410_capture_group_rank_2026-09-23.json")


def mean(values):
    return sum(values) / len(values)


def paired_bootstrap(group_scores, first, second, groups, draws=10000):
    rng = random.Random(20260923)
    differences = [group_scores[first][g] - group_scores[second][g] for g in groups]
    sampled = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(draws))
    return {"first_minus_second": mean(differences), "first_better_groups": sum(d > 0 for d in differences),
            "groups": len(groups), "bootstrap_95pct": [sampled[250], sampled[9749]]}


def main():
    scores = json.loads(SCORES.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    test = {r["sequence"]: r["filename_group"] for r in audit["per_sequence"] if r["split"] == "test"}
    excluded = set(audit["test_filename_group_overlap_train_or_val"])
    assert len(test) == 120 and len(excluded) == 12 and excluded <= test.keys()
    rows = []
    per_tracker_group_scores = {}
    for name, tracker in scores.items():
        videos = tracker["seq_wise"]
        assert set(videos) == set(test), name
        groups = defaultdict(list)
        disjoint_groups = defaultdict(list)
        for video, score in videos.items():
            groups[test[video]].append(score["success_score"])
            if video not in excluded:
                disjoint_groups[test[video]].append(score["success_score"])
        official = mean([score["success_score"] for score in videos.values()])
        assert abs(official - tracker["overall"]["success_score"]) < 1e-10
        per_tracker_group_scores[name] = {g: mean(x) for g, x in disjoint_groups.items()}
        rows.append({"tracker": name, "official_video_macro": official,
                     "disjoint_video_macro": mean([videos[v]["success_score"] for v in test if v not in excluded]),
                     "all_capture_group_macro": mean([mean(x) for x in groups.values()]),
                     "disjoint_capture_group_macro": mean([mean(x) for x in disjoint_groups.values()])})
    metrics = ["official_video_macro", "disjoint_video_macro", "all_capture_group_macro",
               "disjoint_capture_group_macro"]
    for metric in metrics:
        for rank, row in enumerate(sorted(rows, key=lambda r: (-r[metric], r["tracker"])), 1):
            row[metric + "_rank"] = rank
    result = {"status": "exploratory_reanalysis_of_author_released_scores",
              "score_file_sha256": hashlib.sha256(SCORES.read_bytes()).hexdigest(),
              "audit_file_sha256": hashlib.sha256(AUDIT.read_bytes()).hexdigest(),
              "metric": "author success_score; within-group video mean, then equal capture-group mean",
              "capture_group_is_filename_proxy": True,
              "test_videos": len(test), "excluded_videos": len(excluded),
              "test_groups": len(set(test.values())),
              "disjoint_groups": len({test[v] for v in test if v not in excluded}),
              "disjoint_group_sizes": sorted([sum(test[v] == group for v in test if v not in excluded)
                                              for group in {test[v] for v in test if v not in excluded}]),
              "trackers": sorted(rows, key=lambda r: r["official_video_macro_rank"])}
    disjoint_group_names = sorted({test[v] for v in test if v not in excluded})
    official_top10 = {r["tracker"] for r in rows if r["official_video_macro_rank"] <= 10}
    group_top10 = {r["tracker"] for r in rows if r["disjoint_capture_group_macro_rank"] <= 10}
    result["official_vs_disjoint_group_top10_shared"] = len(official_top10 & group_top10)
    result["official_vs_disjoint_group_changed_ranks"] = sum(
        r["official_video_macro_rank"] != r["disjoint_capture_group_macro_rank"] for r in rows)
    result["exploratory_paired_group_checks"] = {
        "Super_DiMP_vs_Unicorn-Large": paired_bootstrap(per_tracker_group_scores, "Super_DiMP", "Unicorn-Large", disjoint_group_names),
        "SiamRCNN_vs_GlobalTrack": paired_bootstrap(per_tracker_group_scores, "SiamRCNN", "GlobalTrack", disjoint_group_names)}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for metric in metrics:
        print(metric, [(r["tracker"], round(r[metric], 4)) for r in
                       sorted(rows, key=lambda r: r[metric], reverse=True)[:5]])
    print("groups", result["test_groups"], result["disjoint_groups"])


if __name__ == "__main__":
    main()
