"""Audit all public BFMD singles hit events against released TrackNet rows."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import requests


FOLDERS = {"shuttle": "1VHsTrlQ4uDE3KSPTGZnsVCLUUT-DSSOv",
           "hit_inferred": "10lN_p3GP0hfPcMAgpTOqGvjQOvClUPWQ"}


def list_folder(folder):
    response = requests.get(f"https://drive.google.com/drive/folders/{folder}", timeout=30)
    response.raise_for_status()
    return {name.removesuffix(".json Unknown"): file_id
            for file_id, name in re.findall(r'data-id="([^"]+)"[^>]*data-tooltip="([^"]+)"', response.text)
            if name.endswith(".json Unknown")}


def fetch(file_id, path):
    if path.exists():
        raw = path.read_bytes()
    else:
        response = requests.get("https://drive.google.com/uc",
                                params={"export": "download", "id": file_id}, timeout=60)
        response.raise_for_status()
        raw = response.content
        json.loads(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return json.loads(raw), len(raw), hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    listed = {kind: list_folder(folder) for kind, folder in FOLDERS.items()}
    matches = sorted(set(listed["shuttle"]) & set(listed["hit_inferred"]))
    rows = []
    for name in matches:
        data, source = {}, {}
        for kind in FOLDERS:
            data[kind], size, sha = fetch(listed[kind][name], args.download_dir / kind / f"{name}.json")
            source[kind] = {"google_drive_file_id": listed[kind][name], "bytes": size, "sha256": sha}
        hits = data["hit_inferred"]["hits"]
        shuttle = data["shuttle"]["predictions"][0]["result"][0]["value"]["sequence"]
        hit_frames = [int(hit["frame"]) for hit in hits]
        shuttle_frames = [int(point["frame"]) for point in shuttle if point.get("enabled", True)]
        frame_set = set(shuttle_frames)
        coverage = {str(radius): sum(any(frame + offset in frame_set
                                         for offset in range(-radius, radius+1)) for frame in hit_frames)
                    for radius in (0, 1, 3)}
        row = {
            "match": name, "n_hits_declared": data["hit_inferred"].get("n_hits"),
            "hit_rows": len(hits), "unique_hit_frames": len(set(hit_frames)),
            "complete_actor_fields": sum(bool(hit.get("side")) and bool(hit.get("player")) for hit in hits),
            "shuttle_rows": len(shuttle), "unique_shuttle_frames": len(frame_set),
            "shuttle_frame_range": [min(frame_set), max(frame_set)] if frame_set else None,
            "hit_coordinate_available": coverage, "sources": source}
        rows.append(row)
        print(name, len(hits), len(shuttle), coverage, flush=True)
    summary = {"matches": len(rows), "hit_rows": sum(r["hit_rows"] for r in rows),
               "shuttle_rows": sum(r["shuttle_rows"] for r in rows),
               "hit_coordinate_available": {str(radius): sum(r["hit_coordinate_available"][str(radius)] for r in rows)
                                            for radius in (0, 1, 3)},
               "matches_with_any_hit": sum(r["hit_rows"] > 0 for r in rows)}
    output = {"protocol": "bfmd_public_hit_shuttle_gate_freeze_2026-09-24.json",
              "source_folders": FOLDERS, "summary": summary, "per_match": rows}
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
