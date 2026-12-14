import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def roc_auc(labels, scores):
    pairs = sorted(zip(scores, labels))
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = rank
        i = j
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    rank_sum = sum(r for r, (_, y) in zip(ranks, pairs) if y)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def average_precision(labels, scores):
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    positives = sum(labels)
    found = 0
    total = 0.0
    for rank, idx in enumerate(order, 1):
        if labels[idx]:
            found += 1
            total += found / rank
    return total / positives


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    rows = json.loads(raw)["event_rows"]
    labels = [int(r["both_teachers_failed_gt16"]) for r in rows]
    signals = {
        "negative_expanded_max_softmax": [-r["softmax_max"] for r in rows],
        "expanded_entropy": [r["softmax_entropy"] for r in rows],
        "negative_teacher_only_max_softmax": [-r["teacher_only_softmax_max"] for r in rows],
        "teacher_only_entropy": [r["teacher_only_softmax_entropy"] for r in rows],
        "teacher_disagreement": [r["teacher_disagreement"] for r in rows],
        "invisible_teacher_count": [2 - int(r["cotracker_visible"]) - int(r["tapir_visible"]) for r in rows],
    }
    videos = sorted({r["video"] for r in rows})
    result = {
        "status": "EXPLORATORY_BALANCED_OBSERVED_VIDEOS",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "events": len(rows),
        "positive_all_wrong": sum(labels),
        "videos": len(videos),
        "signals": {},
    }
    for name, scores in signals.items():
        per_video = {}
        for video in videos:
            idx = [i for i, r in enumerate(rows) if r["video"] == video]
            ys = [labels[i] for i in idx]
            ss = [scores[i] for i in idx]
            per_video[video] = {
                "n": len(idx),
                "positive": sum(ys),
                "auroc": roc_auc(ys, ss) if 0 < sum(ys) < len(ys) else None,
                "average_precision": average_precision(ys, ss) if sum(ys) else None,
            }
        result["signals"][name] = {
            "event_auroc": roc_auc(labels, scores),
            "event_average_precision": average_precision(labels, scores),
            "video_macro_auroc": sum(v["auroc"] for v in per_video.values() if v["auroc"] is not None) / sum(v["auroc"] is not None for v in per_video.values()),
            "per_video": per_video,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
