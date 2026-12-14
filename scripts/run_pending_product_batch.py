from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import requests


IMAGE_KEYS = {"dataUrl", "image_data_url"}
EXPECTED_ACTION_VERSION = "single-shot-action-2026-09-30.1"
VIEW_BY_SOURCE = {
    "BV12HQbBHE2D": "side_far",
    "BV1854y1U7N1": "side_far",
    "BV18BQnBBEfY": "very_far",
    "BV1b6421M7ER": "side",
    "BV1Bb411P717": "rear_quarter",
    "BV1CA4m1F7nH": "side_far",
    "BV1dkDCBgEKZ": "side_far",
    "BV1dnwxzQEUT": "side",
    "BV1Dr4y187zm": "side",
    "BV1oh4y1Q7RT_P01": "rear",
    "BV1oh4y1Q7RT_P02": "front_quarter",
    "BV1PLdSBQEdE": "side_far",
    "BV1qJd3BeESP": "rear",
    "BV1ZjoPBjELQ": "rear",
}


def source_group(filename: str) -> str:
    match = re.match(r"(BV[^_]+)(?:_(P\d+))?", filename)
    if not match:
        return Path(filename).stem
    base, part = match.groups()
    return f"{base}_{part}" if base == "BV1oh4y1Q7RT" and part else base


def strip_images(value: object) -> object:
    if isinstance(value, dict):
        return {key: strip_images(item) for key, item in value.items() if key not in IMAGE_KEYS}
    if isinstance(value, list):
        return [strip_images(item) for item in value]
    return value


def freeze_blind_ledger(manifest: dict, destination: Path) -> None:
    entries = []
    for item in manifest["videos"]:
        group = source_group(item["file"])
        entries.append({
            "file": item["file"],
            "sheet": item["sheet"],
            "sample_frames": item["sample_frames"],
            "source_group": group,
            "action_visibility": "uncertain_far" if group == "BV18BQnBBEfY" else "shot_visible",
            "view": VIEW_BY_SOURCE.get(group, "mixed_or_source_specific"),
        })
    payload = {
        "frozen_before_system_run": True,
        "review_date": "2026-09-30",
        "review_scope": "Eight evenly spaced raw frames per video; coarse shot eligibility and view only, not exact release or diagnosis labels.",
        "video_count": len(entries),
        "entries": entries,
    }
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def report_is_current(path: Path, require_research_eye: bool = False) -> bool:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        fusion = report["release_fusion"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    provenance = report.get("analysis_provenance", {})
    research_status = provenance.get("research_eye_execution_status", provenance.get("research_eye_status"))
    return provenance.get("action_measurement_version") == EXPECTED_ACTION_VERSION and not (
        fusion.get("status") == "ok"
        and "release_event_unverified" in (fusion.get("risk_flags") or [])
    ) and not (
        require_research_eye
        and (not provenance.get("research_eye_requested") or research_status in {None, "NOT_RUN", "ERROR_FALLBACK_TO_LEGACY_EYE"})
    )


def baseline_needs_research(reports: Path, filename: str) -> bool:
    try:
        report = json.loads((reports / f"{Path(filename).stem}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return report.get("release_measurement", {}).get("status") == "INSUFFICIENT_DATA"


def filter_selection(videos: list[dict], selection_manifest: Path | None) -> list[dict]:
    if selection_manifest is None:
        return videos
    selected = {
        item["file"]
        for item in json.loads(selection_manifest.read_text(encoding="utf-8"))["videos"]
    }
    return [item for item in videos if item["file"] in selected]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable old-system + coordination V2 baseline over pending shots.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8020/api/analyze")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--baseline-reports", type=Path, help="Only run videos whose baseline release measurement is insufficient.")
    parser.add_argument("--selection-manifest", type=Path, help="Only run filenames listed in another manifest.")
    parser.add_argument("--require-research-eye", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("--shard-index must be between 0 and --shard-count - 1")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    freeze_blind_ledger(manifest, args.output / "blind_review_ledger.json")
    all_videos = filter_selection(manifest["videos"], args.selection_manifest)[: args.limit]
    if args.baseline_reports:
        all_videos = [item for item in all_videos if baseline_needs_research(args.baseline_reports, item["file"])]
    videos = [
        (ordinal, item)
        for ordinal, item in enumerate(all_videos, 1)
        if (ordinal - 1) % args.shard_count == args.shard_index
    ]
    summary_path = args.output / "batch_events.jsonl"

    for ordinal, item in videos:
        destination = args.output / "reports" / f"{Path(item['file']).stem}.json"
        if destination.exists() and report_is_current(destination, args.require_research_eye):
            print(json.dumps({"ordinal": ordinal, "file": item["file"], "status": "SKIP"}, ensure_ascii=False), flush=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        event = {"ordinal": ordinal, "total": len(all_videos), "file": item["file"]}
        try:
            with Path(item["path"]).open("rb") as stream:
                response = requests.post(
                    args.url,
                    files={"file": (item["file"], stream, "video/mp4")},
                    timeout=900,
                )
            response.raise_for_status()
            payload = strip_images(response.json())
            destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            provenance = payload.get("analysis_provenance", {})
            research_status = provenance.get("research_eye_execution_status", provenance.get("research_eye_status"))
            event.update(
                status="EYE_ERROR" if args.require_research_eye and research_status == "ERROR_FALLBACK_TO_LEGACY_EYE" else "OK",
                research_eye_status=research_status,
                seconds=round(time.monotonic() - started, 2),
            )
        except Exception as exc:
            event.update(status="ERROR", seconds=round(time.monotonic() - started, 2), error=f"{type(exc).__name__}: {exc}")
        with summary_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        print(json.dumps(event, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
