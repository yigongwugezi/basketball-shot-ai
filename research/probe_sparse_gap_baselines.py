"""Train-split-only diagnostic: predict one hidden visible ball label."""

import csv
import io
import json
import math
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median

from audit_racketvision import SPORTS, get


def one_clip(item):
    sport, match, rally = item
    path = f"{sport}/all/{match}/csv/{rally}_ball.csv"
    rows = list(csv.DictReader(io.StringIO(get(path))))
    rows = [
        (int(r["Frame"]), int(r["Visibility"]), float(r["X"]), float(r["Y"]))
        for r in rows
    ]
    return sport, match, path, errors_for_rows(rows)


def errors_for_rows(rows):
    errors = defaultdict(list)
    for a, b, target, d in zip(rows, rows[1:], rows[2:], rows[3:]):
        if not all(r[1] == 1 for r in (a, b, target, d)):
            continue
        dt = target[0] - b[0]
        if min(b[0] - a[0], dt, d[0] - target[0]) <= 0:
            continue
        if max(b[0] - a[0], dt, d[0] - target[0]) > 15:
            continue
        # The target is hidden. Persistence/CV are causal; interpolation sees d.
        predictions = {
            "persistence": (b[2], b[3]),
            "constant_velocity": (
                b[2] + (b[2] - a[2]) * dt / (b[0] - a[0]),
                b[3] + (b[3] - a[3]) * dt / (b[0] - a[0]),
            ),
            "two_sided_linear": (
                b[2] + (d[2] - b[2]) * dt / (d[0] - b[0]),
                b[3] + (d[3] - b[3]) * dt / (d[0] - b[0]),
            ),
        }
        for method, point in predictions.items():
            errors[method].append(math.dist(point, target[2:]))
    return errors


def probe():
    selected = []
    for sport in SPORTS:
        pairs = json.loads(get(f"{sport}/info/train.json"))
        per_match = {}
        for match, rally in pairs:
            per_match.setdefault(match, rally)
        selected += [(sport, m, per_match[m]) for m in sorted(per_match)[:20]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        clip_results = list(pool.map(one_clip, selected))
    summary = {"protocol": "one hidden visible label, four consecutive visible annotations, gaps <=15 frames, train split only", "sports": {}}
    for sport in SPORTS:
        clips = [(m, p, e) for s, m, p, e in clip_results if s == sport]
        all_errors = {name: [v for _, _, e in clips for v in e[name]] for name in ("persistence", "constant_velocity", "two_sided_linear")}
        source_gain = [mean(e["persistence"]) - mean(e["two_sided_linear"]) for _, _, e in clips if e["persistence"]]
        rng = random.Random(20260921)
        draws = sorted(mean(rng.choices(source_gain, k=len(source_gain))) for _ in range(5000))
        wins = {
            method: sum(mean(e[method]) < mean(e["persistence"]) for _, _, e in clips if e["persistence"])
            for method in ("constant_velocity", "two_sided_linear")
        }
        summary["sports"][sport] = {
            "sampled_matches": len(clips),
            "evaluable_matches": sum(bool(e["persistence"]) for _, _, e in clips),
            "evaluable_points": len(all_errors["persistence"]),
            "source_wins_vs_persistence": wins,
            "source_macro_linear_gain_px": round(mean(source_gain), 3),
            "source_bootstrap_95ci_linear_gain_px": [round(draws[125], 3), round(draws[4874], 3)],
            "mean_error_px": {name: round(mean(values), 3) if values else None for name, values in all_errors.items()},
            "median_error_px": {name: round(median(values), 3) if values else None for name, values in all_errors.items()},
            "source_macro_mean_error_px": {
                name: round(mean(mean(e[name]) for _, _, e in clips if e[name]), 3)
                if any(e[name] for _, _, e in clips) else None
                for name in all_errors
            },
            "sources": [
                {"match": m, "path": p, "points": len(e["persistence"]),
                 "mean_error_px": {key: round(mean(values), 3) for key, values in e.items()}}
                for m, p, e in clips
            ],
        }
    return summary


if __name__ == "__main__":
    check = errors_for_rows([(0, 1, 0, 0), (5, 1, 5, 0), (10, 1, 10, 0), (15, 1, 15, 0)])
    assert check["persistence"] == [5.0] and check["two_sided_linear"] == [0.0]
    print(json.dumps(probe(), ensure_ascii=False, indent=2))
