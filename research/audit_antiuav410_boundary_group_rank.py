"""Exploratory ranking with groups supported by conservative pixel-boundary evidence."""

import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).parent
ARCHIVE = Path(r"local/data/public_data/Anti-UAV410.zip")
AUDIT = ROOT / "antiuav410_public_media_audit_2026-09-23.json"
SCORES = Path(r"local/data/public_data/Anti-UAV410_official_repo/reports/AntiUAV410/test/performance.json")
OUT = ROOT / "antiuav410_boundary_group_rank_2026-09-23.json"


def segment(name):
    suffix = name.rsplit("_", 1)[1]
    parts = suffix.split("-")
    return (int(parts[0]), int(parts[-1])) if all(part.isdigit() for part in parts) else None


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def main():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    rows = {r["sequence"]: r for r in audit["per_sequence"] if r["split"] == "test"}
    assert len(rows) == 120
    stems = defaultdict(list)
    for row in rows.values():
        stems[row["filename_group"]].append(row)
    parent = {name: name for name in rows}

    def root(name):
        while parent[name] != name:
            name = parent[name]
        return name

    edges = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        def gray(row, frame):
            key = f"test/{row['sequence']}/{frame:06d}.jpg"
            return cv2.imdecode(np.frombuffer(archive.read(key), np.uint8), cv2.IMREAD_GRAYSCALE)

        for stem, clips in sorted(stems.items()):
            clips = [r for r in clips if segment(r["sequence"]) is not None]
            clips.sort(key=lambda r: segment(r["sequence"])[0])
            for before, after in zip(clips, clips[1:]):
                if segment(after["sequence"])[0] != segment(before["sequence"])[1] + 1:
                    continue
                first_before = gray(before, 1)
                last_before = gray(before, before["frames_jpg"])
                first_after = gray(after, 1)
                if not (first_before.shape == last_before.shape == first_after.shape):
                    continue
                boundary_mad = float(np.abs(last_before.astype(float) - first_after.astype(float)).mean())
                control_mad = float(np.abs(first_before.astype(float) - first_after.astype(float)).mean())
                corr = float(np.corrcoef(last_before.ravel(), first_after.ravel())[0, 1])
                merge = corr >= 0.99 and boundary_mad <= 2 and control_mad >= 5 and control_mad >= 3 * boundary_mad
                edges.append({"stem": stem, "before": before["sequence"], "after": after["sequence"],
                              "boundary_mad_255": boundary_mad, "first_to_first_mad_255": control_mad,
                              "boundary_corr": corr, "merged": merge})
                if merge:
                    parent[root(after["sequence"])] = root(before["sequence"])
    components = defaultdict(list)
    for name in rows:
        components[root(name)].append(name)
    component_of = {name: group for group, names in components.items() for name in names}
    excluded = set(audit["test_filename_group_overlap_train_or_val"])
    assert len(excluded) == 12
    scores = json.loads(SCORES.read_text(encoding="utf-8"))
    result_rows = []
    for name, model in scores.items():
        per_video = model["seq_wise"]
        assert set(per_video) == set(rows)
        by_component = defaultdict(list)
        disjoint_by_component = defaultdict(list)
        by_stem = defaultdict(list)
        for video, data in per_video.items():
            by_component[component_of[video]].append(data["success_score"])
            if video not in excluded:
                disjoint_by_component[component_of[video]].append(data["success_score"])
            by_stem[rows[video]["filename_group"]].append(data["success_score"])
        official = mean(x["success_score"] for x in per_video.values())
        assert abs(official - model["overall"]["success_score"]) < 1e-10
        result_rows.append({"tracker": name, "official_video_macro": official,
                            "boundary_component_macro": mean(mean(x) for x in by_component.values()),
                            "disjoint_video_macro": mean(per_video[v]["success_score"] for v in rows if v not in excluded),
                            "disjoint_boundary_component_macro": mean(mean(x) for x in disjoint_by_component.values()),
                            "filename_stem_macro": mean(mean(x) for x in by_stem.values())})
    for metric in ("official_video_macro", "boundary_component_macro", "disjoint_video_macro",
                   "disjoint_boundary_component_macro", "filename_stem_macro"):
        for rank, row in enumerate(sorted(result_rows, key=lambda r: (-r[metric], r["tracker"])), 1):
            row[metric + "_rank"] = rank
    result = {"protocol": "antiuav410_boundary_group_rank_freeze_2026-09-23.json",
              "score_sha256": hashlib.sha256(SCORES.read_bytes()).hexdigest(),
              "source_archive_sha256_from_media_audit": audit["archive_sha256"],
              "tested_adjacent_test_boundaries": len(edges), "passing_boundaries": sum(e["merged"] for e in edges),
              "boundary_components": len(components), "filename_stems": len(stems),
              "disjoint_videos": len(rows) - len(excluded),
              "disjoint_boundary_components": len({component_of[v] for v in rows if v not in excluded}),
              "component_sizes": sorted(len(x) for x in components.values()),
              "edges": edges, "trackers": sorted(result_rows, key=lambda r: r["official_video_macro_rank"])}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("tested_adjacent_test_boundaries", "passing_boundaries",
                                               "boundary_components", "filename_stems")}, indent=2))
    for metric in ("official_video_macro", "boundary_component_macro", "disjoint_video_macro",
                   "disjoint_boundary_component_macro", "filename_stem_macro"):
        print(metric, [(r["tracker"], r[metric + "_rank"]) for r in
                       sorted(result_rows, key=lambda r: r[metric], reverse=True)[:10]])


if __name__ == "__main__":
    main()
