"""Score frozen research replay predictions against inclusive first-separation intervals."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def score(records, references):
    rows = []
    for item in references:
        pred = records[item["id"]]
        interval = item["reference_interval"]
        row = dict(id=item["id"], interval=interval, decision=pred["decision"])
        for key in ("baseline", "prediction"):
            value = pred[key]
            row[key] = value
            row[key+"_error"] = (max(interval[0]-value, value-interval[1], 0)
                                 if interval and value is not None else None)
        rows.append(row)
    summary = {}
    for key in ("baseline", "prediction"):
        errors = [r[key+"_error"] for r in rows if r[key+"_error"] is not None]
        matched = [r[key+"_error"] for r in rows if r["baseline_error"] is not None and r["prediction_error"] is not None]
        summary[key] = dict(timed=len(errors), inside_interval=errors.count(0),
                            within_one=sum(e <= 1 for e in errors), mae=mean(errors) if errors else None,
                            matched_count=len(matched), matched_mae=mean(matched) if matched else None,
                            false_positive_clips=sum(not r["interval"] and r[key] is not None for r in rows))
    return dict(summary=summary, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    root = parser.parse_args().reports
    prediction = root / "multicandidate_v1_42_people.json"
    reference = root / "ai_visual_review_v1.json"
    predictions = json.loads(prediction.read_text(encoding="utf8"))
    references = json.loads(reference.read_text(encoding="utf8"))["cases"]
    assert set(predictions["results"]) == {r["id"] for r in references}
    result = score(predictions["results"], references)
    result.update(evaluation="development, AI unblinded interval references",
                  prediction_sha256=hashlib.sha256(prediction.read_bytes()).hexdigest(),
                  reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
    (root / "multicandidate_v1_scores.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result["summary"])
