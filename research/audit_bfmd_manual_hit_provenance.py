"""Join BFMD hit_inferred frames to exact manual Label Studio hit marks."""

import argparse
import json
from pathlib import Path

from audit_bfmd_public_hit_shuttle_gate import fetch, list_folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument("--hit-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shots = list_folder("1X4kO3QP9JUaUAVvaDQHeXNpjYKsg80F9")
    rows = []
    for hit_file in sorted(args.hit_dir.glob("*.json")):
        name = hit_file.stem
        shot, size, sha = fetch(shots[name], args.download_dir / f"{name}.json")
        inferred = json.loads(hit_file.read_text())
        manual_hits = []
        all_single = 0
        for entry in shot["annotations"][0]["result"]:
            if entry.get("origin") != "manual":
                continue
            labels = entry["value"].get("timelinelabels", [])
            for span in entry["value"].get("ranges", []):
                if span["start"] == span["end"]:
                    all_single += 1
                    if "hit" in labels:
                        manual_hits.append(int(span["start"]))
        inferred_frames = [int(hit["frame"]) for hit in inferred["hits"]]
        manual_set = set(manual_hits)
        row = {"match": name, "manual_hit_rows": len(manual_hits),
               "manual_hit_unique_frames": len(manual_set),
               "manual_single_frame_annotations_all_labels": all_single,
               "inferred_hit_rows": len(inferred_frames),
               "inferred_exact_manual_hit": sum(frame in manual_set for frame in inferred_frames),
               "manual_hit_missing_from_inferred": sum(frame not in set(inferred_frames) for frame in manual_hits),
               "shot_type_source": {"google_drive_file_id": shots[name], "bytes": size, "sha256": sha}}
        rows.append(row)
        print(name, row["manual_hit_rows"], row["inferred_exact_manual_hit"], flush=True)
    output = {"protocol": "bfmd_manual_hit_provenance_freeze_2026-09-24.json",
              "summary": {"matches": len(rows),
                          "manual_hit_rows": sum(r["manual_hit_rows"] for r in rows),
                          "inferred_hit_rows": sum(r["inferred_hit_rows"] for r in rows),
                          "inferred_exact_manual_hit": sum(r["inferred_exact_manual_hit"] for r in rows),
                          "manual_hit_missing_from_inferred": sum(r["manual_hit_missing_from_inferred"] for r in rows)},
              "per_match": rows}
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
