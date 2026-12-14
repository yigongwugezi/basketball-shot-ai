"""Six-match held-out temporal spotting with both published truth versions."""

import datetime as dt
import json
from collections import Counter
from pathlib import Path

import numpy as np

import evaluate_vnl_full_frame_light_spotter as base


OUT = Path(__file__).with_name("vnl_match_holdout_light_spotter_2026-09-28.json")
END_UTC = dt.datetime(2026, 9, 27, 21, 0, tzinfo=dt.timezone.utc)


def main():
    raw, published = base.load("csv_train"), base.load("train")
    matches = sorted({row["video"].split("/", 1)[0] for row in raw})
    assert len(matches) == 6
    result = {"protocol": "VNL_FULL_FRAME_LIGHT_SPOTTER_FREEZE_2026-09-28.md",
              "matches": {}, "training_versions": ["csv_train", "train"],
              "evaluation_versions": ["csv_train", "train"]}
    for match in matches:
        if dt.datetime.now(dt.timezone.utc) >= END_UTC:
            print("deadline_before", match, flush=True)
            break
        x, yc, yj, excluded = base.training_set(excluded_match=match)
        held = {"csv_train": [r for r in raw if r["video"].split("/", 1)[0] == match],
                "train": [r for r in published if r["video"].split("/", 1)[0] == match]}
        assert [r["video"] for r in held["csv_train"]] == [r["video"] for r in held["train"]]
        score = {"train_shape": list(x.shape), "excluded_ambiguous": excluded,
                 "rallies": len(held["train"]),
                 "truth_support": {source: dict(Counter(e["label"] for r in truth for e in r["events"]))
                                   for source, truth in held.items()}, "models": {}}
        for source, y in (("csv_train", yc), ("train", yj)):
            model = base.make_pipeline(base.StandardScaler(), base.LogisticRegression(
                C=1, max_iter=2000, class_weight="balanced", random_state=42))
            model.fit(x, y)
            assert list(model[-1].classes_) == list(range(len(base.LABELS)))
            pred = base.predict_split(model, held["train"])
            scores = {}
            for truth_source, truth in held.items():
                aps, _ = base.author_score.compute_mAPs(truth, pred, tolerances=[0, 1, 2, 4])
                scores[truth_source] = {"mAP_by_tolerance": [float(v) for v in aps],
                                        "mAP_mean": float(np.mean(aps))}
            score["models"][source] = {"scores": scores,
                                       "events_after_nms": sum(len(r["events"]) for r in pred),
                                       "predictions": pred}
            print(match, source, {k: round(v["mAP_mean"], 4) for k, v in scores.items()}, flush=True)
        result["matches"][match] = score
        OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("completed_matches", len(result["matches"]), "/", len(matches), flush=True)


if __name__ == "__main__":
    main()
