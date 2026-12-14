"""Compare frozen WASB thresholds with a simple two-anchor weak-candidate gate."""

import json
import os
import sys
from pathlib import Path

import numpy as np

src = Path("local/data/model_zoo/P-EYE-01/WASB-SBDT/src")
sys.path.insert(0, str(src))
np.Inf = np.inf
from utils.evaluator import Evaluator  # noqa: E402

root = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets/tennis")
out = Path("local/data/experiments/WASB_OFFICIAL_SOCCER_REPRO_20260930")
mode = sys.argv[1]
assert mode in ("dev", "test", "badminton_pilot", "soccer_pilot", "badminton_full", "soccer_full")
games = (["game7"] if mode == "dev" else ["test_match3"] if mode == "badminton_pilot"
         else ["test_match1", "test_match2", "test_match3"] if mode == "badminton_full"
         else ["ID-5", "ID-6"] if mode == "soccer_full"
         else ["ID-5"] if mode == "soccer_pilot" else ["game8", "game9", "game10"])
if mode == "dev":
    base = json.loads((out / "tennis_game7_thr05_with_predictions.json").read_text())
    weak = json.loads((out / "tennis_game7_thr03_with_predictions.json").read_text())
elif mode == "badminton_pilot":
    clip_out = out / "diagnostic_badminton_match3_1_09_15"
    base = json.loads((clip_out / "per_frame.json").read_text())
    weak = json.loads((clip_out / "heatmap_probe_thr03_with_predictions.json").read_text())
    for row in base:
        row["pred_score"] = row["score"]
elif mode == "soccer_pilot":
    clip_out = out / "diagnostic_id5_2400_2549"
    base = json.loads((clip_out / "per_frame.json").read_text())
    weak = json.loads((clip_out / "heatmap_probe_thr03_with_predictions.json").read_text())
    for row in base:
        row["pred_score"] = row["score"]
elif mode == "badminton_full":
    base = json.loads((out / "badminton_full_thr05_predictions.json").read_text())
    weak = json.loads((out / "badminton_full_thr03_predictions.json").read_text())
elif mode == "soccer_full":
    base = json.loads((out / "soccer_full_thr05_predictions.json").read_text())
    weak = json.loads((out / "soccer_full_thr03_predictions.json").read_text())
else:
    base = json.loads((out / "tennis_full_step3" / "per_frame.json").read_text())
    weak = json.loads((out / "tennis_full_step3" / "heatmap_probe_thr03_with_predictions.json").read_text())
    for row in base:
        row["pred_score"] = row["score"]
assert len(base) == len(weak) and all(a["gt_xy"] == b["gt_xy"] for a, b in zip(base, weak))

spans = []
start = 0
if mode in ("badminton_pilot", "soccer_pilot"):
    spans = [(games[0], "1_09_15" if mode == "badminton_pilot" else "2400_2549", 0, len(base))]
    start = len(base)
else:
    for game in games:
        if mode == "soccer_full":
            frame_dir = Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets/soccer/frames") / game
            end = start + len(list(frame_dir.glob("*.png"))) // 3 * 3
            spans.append((game, game, start, end))
            start = end
            continue
        clip_root = (Path("local/data/public_data/downloads/wasb_reproduction_20260930/datasets/badminton")
                     / game / "frame") if mode == "badminton_full" else root / game
        for clip in sorted(clip_root.iterdir()):
            if clip.is_dir():
                if mode == "badminton_full":
                    csv_path = clip_root.parent / "csv" / f"{clip.name}_ball.csv"
                    with csv_path.open(encoding="utf-8-sig") as labels:
                        frame_count = sum(1 for _ in labels) - 1
                else:
                    frame_count = len(list(clip.glob("*.jpg")))
                end = start + frame_count // 3 * 3
                spans.append((game, clip.name, start, end))
                start = end
assert start == len(base)


def score(predictions, reference=base):
    ev = Evaluator({"runner": {"eval": {"dist_threshold": 4}}})
    assert len(reference) == len(predictions)
    for row, pred in zip(reference, predictions):
        ev.eval_single_frame(pred["pred_xy"] or (0, 0), pred["pred_xy"] is not None,
                             pred.get("pred_score") or 0, row["gt_xy"] or (0, 0), row["gt_xy"] is not None)
    return {"tp": ev.tp_all, "tn": ev.tn_all, "fp1": ev.fp1_all, "fp2": ev.fp2_all,
            "fn": ev.fn_all, "f1": round(ev.f1, 6), "ap": round(ev.ap, 6)}


def gated(max_gap, radius):
    result = [dict(x) for x in base]
    for _, _, first, last in spans:
        for i in range(first, last):
            if result[i]["pred_xy"] is not None or weak[i]["pred_xy"] is None:
                continue
            left, right = i - 1, i + 1
            while left >= first and base[left]["pred_xy"] is None:
                left -= 1
            while right < last and base[right]["pred_xy"] is None:
                right += 1
            if left < first or right >= last or right - left - 1 > max_gap:
                continue
            p = np.asarray(base[left]["pred_xy"])
            q = np.asarray(base[right]["pred_xy"])
            interp = p + (q - p) * ((i - left) / (right - left))
            if np.linalg.norm(np.asarray(weak[i]["pred_xy"]) - interp) <= radius:
                result[i] = dict(weak[i])
    return result


def accepted_stats(reference, predictions):
    accepted = [i for i, (old, new) in enumerate(zip(reference, predictions))
                if old["pred_xy"] is None and new["pred_xy"] is not None]
    return {
        "accepted": len(accepted),
        "correct": int(sum(reference[i]["gt_xy"] is not None and
                       np.linalg.norm(np.asarray(predictions[i]["pred_xy"]) - reference[i]["gt_xy"]) < 4
                       for i in accepted)),
        "false_presence": sum(reference[i]["gt_xy"] is None for i in accepted),
    }


if mode == "dev":
    trials = []
    for gap in (3, 6, 12):
        for radius in (8, 16, 32, 64):
            metric = score(gated(gap, radius))
            trials.append({"max_gap": gap, "radius": radius, **metric})
    best = max(trials, key=lambda x: (x["f1"], -x["fp2"], -x["fp1"], -x["max_gap"], -x["radius"]))
    path = out / "tennis_weak_gate_dev_choice.json"
    path.write_text(json.dumps({"base": score(base), "weak": score(weak), "trials": trials,
                                "chosen": best}, indent=2), encoding="utf-8")
    print("Dev base", score(base), "weak", score(weak), "chosen", best)
    print("Saved", path)
else:
    choice = json.loads((out / "tennis_weak_gate_dev_choice.json").read_text())["chosen"]
    combined = gated(choice["max_gap"], choice["radius"])
    if mode == "badminton_full":
        (out / "badminton_full_gate_predictions.json").write_text(json.dumps(combined), encoding="utf-8")
    print("Test base", score(base), "weak", score(weak), "gate", score(combined),
          "accepted", accepted_stats(base, combined))
    games_out = {}
    for game in games:
        first = min(s for g, _, s, _ in spans if g == game)
        last = max(e for g, _, _, e in spans if g == game)
        games_out[game] = {"base": score(base[first:last], base[first:last]),
                           "weak": score(weak[first:last], base[first:last]),
                           "gate": score(combined[first:last], base[first:last]),
                           "accepted": accepted_stats(base[first:last], combined[first:last])}
    filename = {"badminton_pilot": "badminton_weak_gate_pilot_result.json",
                "soccer_pilot": "soccer_weak_gate_pilot_result.json",
                "badminton_full": "badminton_weak_gate_full_result.json",
                "soccer_full": "soccer_weak_gate_full_result.json"}.get(mode, "tennis_weak_gate_test_result.json")
    path = out / filename
    path.write_text(json.dumps({"choice": choice, "overall": {"base": score(base), "weak": score(weak),
                               "gate": score(combined), "accepted": accepted_stats(base, combined)},
                               "by_game": games_out}, indent=2), encoding="utf-8")
    print("Saved", path)
