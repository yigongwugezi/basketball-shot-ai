from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.clean25 import historical_hash_index, main_videos, sha256_file, video_metadata, videos_in_source_folder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=Path(r"local/data/raw/bilibili"))
    parser.add_argument("--benchmark-root", type=Path, default=Path(r"local/data/benchmarks/P-EYE-01"))
    parser.add_argument("--output", type=Path, default=Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    history = historical_hash_index(args.benchmark_root, args.output)
    sources = []
    for number, path in enumerate(main_videos(args.raw_root), 1):
        digest = sha256_file(path)
        folder_overlaps = []
        for member in videos_in_source_folder(path):
            member_digest = digest if member == path else sha256_file(member)
            if member_digest in history:
                folder_overlaps.append({"folder_member_path": str(member), "folder_member_sha256": member_digest, "historical_records": history[member_digest]})
        overlaps = sorted({record for item in folder_overlaps for record in item["historical_records"]}, key=str.casefold)
        fresh = not overlaps
        sources.append({
            "source_id": f"SRC_{number:03d}",
            "folder_name": path.parent.name,
            "absolute_path": str(path),
            "file_name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": digest,
            **video_metadata(path),
            "fresh_candidate": fresh,
            "role": "CLEAN25_FRESH_CANDIDATE" if fresh else "DEVELOPMENT_OR_PREVIOUSLY_USED",
            "benchmark_overlap": overlaps,
            "folder_member_overlap": folder_overlaps,
        })
    payload = {
        "schema_version": "CLEAN25_SOURCE_INTAKE_V0",
        "source_selection_rule": "largest video in each first-level folder; ties by full path; source ids by case-insensitive full path",
        "historical_overlap_rule": "source-folder is burned when any contained video has an exact SHA256 match against declared historical manifests/provenance/summaries/run-state files or retained source videos",
        "sources": sources,
    }
    (args.output / "SOURCE_INTAKE.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# CLEAN-25 V0 Source Intake", "", "| Source | Folder | Duration (s) | Resolution | FPS | SHA256 | Role | Benchmark overlap |", "|---|---|---:|---:|---:|---|---|---|"]
    for item in sources:
        overlap = "<br>".join(item["benchmark_overlap"]) or "none"
        lines.append(f'| {item["source_id"]} | {item["folder_name"]} | {item["duration_seconds"]:.3f} | {item["width_px"]}×{item["height_px"]} | {item["fps"]:.6f} | `{item["sha256"]}` | {item["role"]} | {overlap} |')
    (args.output / "SOURCE_INTAKE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"sources": len(sources), "burned": sum(not row["fresh_candidate"] for row in sources), "fresh": sum(row["fresh_candidate"] for row in sources)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
