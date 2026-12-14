"""Freeze a small multi-frame intended-use audit before running the verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiment_itto_reacquisition_certificate import extract_events, load_pair


ROOT = Path(__file__).resolve().parent
SELECTION = ROOT / "itto_mose_proxy_affinity_v1_selection.json"
PROXY_ROOT = Path(r"local/data/public_data/ITTO_hf/proxy_outputs_online_bf16")
OUTPUT = ROOT / "itto_multiframe_set_expansion_audit_v1_freeze.json"


def key(video: str, track: int, frame: int) -> str:
    return hashlib.sha256(f"itto-multiframe-expansion-v1|{video}|{track}|{frame}".encode()).hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    chosen = []
    for item in selection["selected"]["test"]:
        video = item["video_id"]
        arrays = load_pair(PROXY_ROOT, video)
        strata = {"both_teachers_failed_gt16": [], "at_least_one_teacher_success_le16": []}
        for event in extract_events(video, arrays):
            failed = event["errors"]["cotracker"] > 16 and event["errors"]["tapir"] > 16
            stratum = "both_teachers_failed_gt16" if failed else "at_least_one_teacher_success_le16"
            strata[stratum].append({"video_id": video, "track": event["track"], "frame": event["frame"],
                                    "gap": event["gap"], "selection_hash": key(video, event["track"], event["frame"])})
        for stratum, rows in strata.items():
            rows.sort(key=lambda row: row["selection_hash"])
            for row in rows[:5]:
                row["stratum"] = stratum
                chosen.append(row)
    protocol = {
        "protocol": "ITTO_MULTIFRAME_SET_EXPANSION_AUDIT_V1",
        "frozen_before_multiframe_verifier_outputs": "2026-09-23",
        "role": "exploratory intended-use check on already-observed videos; not sealed confirmation",
        "selection_sha256": hashlib.sha256(SELECTION.read_bytes()).hexdigest(),
        "selection": "Per frozen test video and stratum, sort events by sha256(itto-multiframe-expansion-v1|video|track|frame), take first 5 where available.",
        "clip": "All frames from task query frame 0 through the reacquisition frame. All candidate tracks start at the provided query. Teacher tracks use their full prefix. Each external repair track equals the teacher mean prefix and replaces only the final reacquisition point with one label-free NCC proposal.",
        "candidate_sets": {"teacher_only": ["cotracker", "tapir", "mean"],
                           "expanded": ["cotracker", "tapir", "mean", "20 NCC proposals"]},
        "model": {"trackon_commit": "04efe8a137bd76e45e07382f02748794c9b61a96",
                  "verifier_checkpoint_sha256": "96de11d84f62bd6b874469b1d5fe51a154f1bb73af3550d86dcba3760ede11b3",
                  "weights_frozen": True},
        "primary_falsifier": "If multi-frame expanded verifier success does not fall by at least 10 percentage points versus teacher-only on both-failed events, the two-frame candidate-set-shift evidence does not generalize to intended temporal use.",
        "null_failure_signal": "Report max softmax and entropy on both-teacher-failed events; no post-hoc confidence threshold tuning.",
        "selected": chosen,
        "counts": {s: sum(r["stratum"] == s for r in chosen) for s in sorted({r["stratum"] for r in chosen})},
    }
    OUTPUT.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(protocol["counts"], indent=2))


if __name__ == "__main__":
    main()
