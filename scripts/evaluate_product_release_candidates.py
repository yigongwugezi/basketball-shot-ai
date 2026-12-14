"""Evaluate the product's release-frame selector on frozen video labels."""

import argparse
import hashlib
import json
from pathlib import Path

from backend.main import candidate_frame_indices, video_metadata


def fresh_cases(labels: dict, frozen: dict) -> list[dict]:
    by_case = {int(item["case"]): item for item in frozen["cases"]}
    label_ids = {int(item["case"]) for item in labels["cases"]}
    if (len(by_case) != len(frozen["cases"])
            or len(label_ids) != len(labels["cases"])
            or label_ids != set(by_case)):
        raise ValueError("Fresh labels and frozen manifest cases do not match")
    cases = []
    for item in labels["cases"]:
        entry = by_case[int(item["case"])]
        clip = Path(entry["clip_path"])
        digest = hashlib.sha256(clip.read_bytes()).hexdigest()
        if digest.lower() != entry["clip_sha256"].lower():
            raise ValueError(f"Frozen clip SHA-256 mismatch: {clip}")
        cases.append({
            **item,
            "source": frozen["source_unit"],
            "clip": clip,
            "candidate_id": entry["candidate_id"],
            "clip_sha256": digest,
        })
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path)
    parser.add_argument("--case-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    if args.case_manifest:
        paths = {
            item["clean_case_id"]: Path(item["candidate_clip_path"])
            for item in json.loads(args.case_manifest.read_text(encoding="utf-8"))["cases"]
        }
        cases = [
            {
                "case": item["clean_case_id"],
                "source": item["source_id"],
                "eligible": True,
                "release_frame": item["human_release_reference_frame"],
                "clip": paths[item["clean_case_id"]],
            }
            for item in labels["labels"]
        ]
    else:
        if args.frozen_manifest is None:
            parser.error("--frozen-manifest is required without --case-manifest")
        cases = fresh_cases(
            labels, json.loads(args.frozen_manifest.read_text(encoding="utf-8"))
        )
    rows = []
    for case in cases:
        clip = case["clip"]
        selection = candidate_frame_indices(clip, video_metadata(clip))["release"]
        reference = case["release_frame"]
        rows.append(
            {
                "case": case["case"],
                "source": case.get("source"),
                "candidate_id": case.get("candidate_id"),
                "clip_path": str(clip),
                "clip_sha256": case.get("clip_sha256"),
                "eligible": case["eligible"],
                "reference_frame": reference,
                "selected_frame": selection["frame_index"],
                "selection_method": selection["selection_method"],
                "confidence": selection.get("confidence"),
                "evidence": selection.get("evidence"),
                "absolute_error": (
                    abs(selection["frame_index"] - reference)
                    if reference is not None
                    else None
                ),
            }
        )

    eligible = [row for row in rows if row["eligible"]]
    ineligible = [row for row in rows if not row["eligible"]]
    summary = {
        "eligible_count": len(eligible),
        "mean_absolute_error_frames": (
            sum(row["absolute_error"] for row in eligible) / len(eligible)
            if eligible
            else None
        ),
        "within_3_frames": sum(row["absolute_error"] <= 3 for row in eligible),
        "more_than_10_frames": sum(row["absolute_error"] > 10 for row in eligible),
        "source_count": len({row["source"] for row in rows if row["source"]}),
        "ineligible_count": len(ineligible),
        "ineligible_with_selected_frame": sum(
            row["selected_frame"] is not None for row in ineligible
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
