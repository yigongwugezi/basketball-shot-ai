"""Record one-pass visual labels for the 29 burned product candidates."""

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "research" / "clean25_failure_candidate_snapshot_2026-09-21.json"
OUT = ROOT / "research" / "clean25_failure_candidate_review_v1.json"

# Labels came from raw frame sequences plus exact candidate crops. Ownership is
# deliberately weaker than ballness until an independent reviewer adjudicates.
LABELS = {
    "06": {
        90: ("BALL", "LIKELY_TARGET_SHOT", "descending ball left of basket"),
        97: ("BALL", "LIKELY_TARGET_SHOT", "ball near floor before/at bounce"),
        102: ("BALL", "LIKELY_TARGET_SHOT", "ball rising after bounce"),
        103: ("BALL", "LIKELY_TARGET_SHOT", "ball rising after bounce"),
        104: ("BALL", "LIKELY_TARGET_SHOT", "ball rising after bounce"),
        106: ("BALL", "LIKELY_TARGET_SHOT", "ball rising after bounce"),
        108: ("BALL", "LIKELY_TARGET_SHOT", "ball rising after bounce"),
        110: ("BALL", "LIKELY_TARGET_SHOT", "ball rising near left fence"),
        111: ("BALL", "LIKELY_TARGET_SHOT", "ball rising near left fence"),
    },
    "07": {
        59: ("BALL", "LIKELY_TARGET_SHOT", "ball in upper flight"),
        98: ("BALL", "LIKELY_TARGET_SHOT", "descending ball near left fence"),
        99: ("BALL", "LIKELY_TARGET_SHOT", "descending ball near left fence"),
        100: ("BALL", "LIKELY_TARGET_SHOT", "descending ball near left fence"),
        106: ("BALL", "LIKELY_TARGET_SHOT", "ball near floor"),
    },
    "09": {
        10: ("NOT_BALL", "NOT_APPLICABLE", "player red shorts"),
        11: ("NOT_BALL", "NOT_APPLICABLE", "player red shorts"),
        14: ("NOT_BALL", "NOT_APPLICABLE", "player red shorts"),
        15: ("NOT_BALL", "NOT_APPLICABLE", "player red shorts"),
        45: ("NOT_BALL", "NOT_APPLICABLE", "player red shorts; product selected seed"),
        47: ("BALL", "TARGET_SHOT", "ball rising over rim"),
        50: ("BALL", "TARGET_SHOT", "ball rising over backboard"),
        51: ("BALL", "TARGET_SHOT", "ball rising over backboard"),
        52: ("BALL", "TARGET_SHOT", "ball rising over backboard"),
        57: ("NOT_BALL", "NOT_APPLICABLE", "player red shorts; true ball overhead"),
        64: ("BALL", "TARGET_SHOT", "ball near apex"),
        67: ("BALL", "TARGET_SHOT", "ball descending after apex"),
        91: ("NOT_BALL", "NOT_APPLICABLE", "player red shorts"),
        95: ("NOT_BALL", "NOT_APPLICABLE", "player red shorts"),
        106: ("NOT_BALL", "NOT_APPLICABLE", "player red shorts"),
    },
}


def annotate():
    source_bytes = SNAPSHOT.read_bytes()
    snapshot = json.loads(source_bytes)
    output = {
        "status": "PROVISIONAL_BURNED_SINGLE_VISUAL_REVIEW",
        "review_basis": "raw_video_sequence_and_exact_candidate_crop; prior_model_results_seen; not independent or blinded",
        "snapshot_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "cases": {},
    }
    for case_id, case in snapshot.items():
        short = case_id[-2:]
        rows = []
        for frame in case["frames"]:
            items = frame["specialist"] + frame["general"]
            if len(items) != 1 or frame["frame"] not in LABELS[short]:
                raise ValueError(f"Unreviewed candidate: {case_id} f{frame['frame']}")
            item = items[0]
            ballness, ownership, reason = LABELS[short][frame["frame"]]
            rows.append({
                "frame": frame["frame"], "center": item["center"], "bbox": item["bbox"],
                "source": item["source"], "confidence": item["confidence"],
                "selected": frame["selected"] is not None,
                "ballness": ballness, "ownership": ownership, "visual_reason": reason,
            })
        if {r["frame"] for r in rows} != set(LABELS[short]):
            raise ValueError(f"Label rows mismatch: {case_id}")
        counts = Counter(row["ballness"] for row in rows)
        output["cases"][case_id] = {
            "source_id": case["source_id"], "clip_sha256": case["clip_sha256"],
            "summary": {
                "candidate_count": len(rows), "ball": counts["BALL"],
                "not_ball": counts["NOT_BALL"],
                "selected_ball": sum(r["selected"] and r["ballness"] == "BALL" for r in rows),
                "selected_not_ball": sum(r["selected"] and r["ballness"] == "NOT_BALL" for r in rows),
            },
            "candidates": rows,
        }
    assert sum(x["summary"]["candidate_count"] for x in output["cases"].values()) == 29
    return output


if __name__ == "__main__":
    OUT.write_text(json.dumps(annotate(), ensure_ascii=False, indent=2), encoding="utf-8")
