"""Describe where TrackNet rows resume around missing human hit frames."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts = defaultdict(Counter)
    per_match = []
    for file in sorted((args.dir / "hit_inferred").glob("*.json")):
        hits = json.loads(file.read_text())["hits"]
        shuttle = json.loads((args.dir / "shuttle" / file.name).read_text())["predictions"][0]["result"][0]["value"]["sequence"]
        frames = {int(p["frame"]) for p in shuttle if p.get("enabled", True)}
        row = {"match": file.stem, "types": defaultdict(Counter)}
        for hit in hits:
            kind = hit["shot_type"] if hit["shot_type"] in ("serve", "flick_serve") else "other"
            f = int(hit["frame"])
            for target in (counts[kind], row["types"][kind]):
                target["hits"] += 1
                if f in frames:
                    target["same_frame"] += 1
                    continue
                offset = next((s for radius in range(1, 31) for s in (-radius, radius)
                               if f+s in frames), None)
                target["missing_same_frame"] += 1
                target[str(offset) if offset is not None else "beyond_30"] += 1
        row["types"] = {k: dict(v) for k, v in row["types"].items()}
        per_match.append(row)
    summary = {k: dict(v) for k, v in counts.items()}
    args.output.write_text(json.dumps({"protocol": "bfmd_serve_missingness_freeze_2026-09-24.json",
                                      "summary": summary, "per_match": per_match}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
