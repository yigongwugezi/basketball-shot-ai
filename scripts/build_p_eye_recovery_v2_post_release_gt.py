#!/usr/bin/env python3
"""Freeze the small, manually reviewed post-release GT set for Recovery V2.

The labels come from raw RGB frames and candidate-only sheets.  TAPNext++
outputs were deliberately excluded from the annotation view.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
OUT = DATA / "P_EYE_RECOVERY_V2"

# candidate id None means the basketball is independently visible but absent
# from the frozen X1 candidate pool.  Coordinates are manual pixel centers.
LABELS = {
    5: [(38, "f38:c0", None), (39, "f39:c0", None), (40, "f40:c5", None),
        (41, None, (599.0, 188.0)), (42, "f42:c0", None), (43, None, (559.0, 151.0))],
    7: [(39, None, (628.0, 210.0)), (40, "f40:c0", None), (41, None, (591.0, 174.0)),
        (42, "f42:c0", None), (43, None, (560.0, 149.0)), (44, "f44:c0", None)],
    8: [(41, "f41:c12", None), (42, None, (611.0, 198.0)), (43, None, (595.0, 181.0)),
        (44, None, (579.0, 165.0)), (45, None, (562.0, 151.0)), (46, "f46:c6", None)],
    11: [(41, "f41:c0", None), (42, "f42:c0", None), (43, "f43:c0", None),
         (44, "f44:c0", None), (45, "f45:c0", None), (46, "f46:c0", None)],
    13: [(36, "f36:c0", None), (37, "f37:c0", None), (38, "f38:c0", None),
         (39, "f39:c0", None), (40, "f40:c0", None), (41, None, (468.0, 114.0))],
    14: [(38, "f38:c0", None), (39, "f39:c0", None), (40, "f40:c0", None),
         (41, "f41:c0", None), (42, "f42:c0", None), (43, None, (468.0, 119.0))],
    15: [(42, "f42:c0", None), (43, "f43:c0", None), (44, "f44:c0", None),
         (45, "f45:c0", None), (46, "f46:c0", None), (47, "f47:c0", None)],
    16: [(36, "f36:c0", None), (37, "f37:c0", None), (38, "f38:c0", None),
         (39, "f39:c0", None), (40, "f40:c0", None), (41, "f41:c0", None)],
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    releases = {
        index + 1: row["human_release_reference_frame"]
        for index, row in enumerate(load(DATA / "HUMAN_RELEASE_GT_V1.json")["labels"])
    }
    cases = []
    overlay_dir = OUT / "post_release_gt_overlays"
    zoom_dir = OUT / "post_release_gt_raw_zooms"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    zoom_dir.mkdir(parents=True, exist_ok=True)
    for case, annotations in LABELS.items():
        x1 = load(FIRST / f"CASE_{case:02d}" / "FIRST_PASS_X1.json")
        pools = {
            int(row["frame_index"]): {candidate["observation_id"]: candidate for candidate in row.get("candidates") or []}
            for row in x1.get("diagnostics") or []
        }
        frames = []
        tiles = []
        zooms = []
        for frame, candidate_id, manual_xy in annotations:
            candidate = pools.get(frame, {}).get(candidate_id) if candidate_id else None
            if candidate_id and candidate is None:
                raise KeyError(f"CASE {case:02d} frame {frame}: missing {candidate_id}")
            xy = manual_xy or (float(candidate["center_x_px"]), float(candidate["center_y_px"]))
            confidence = "HIGH" if candidate is not None else "MEDIUM"
            frames.append({
                "frame": frame,
                "release_offset": frame - int(releases[case]),
                "visibility": "VISIBLE",
                "center_xy": [round(float(xy[0]), 4), round(float(xy[1]), 4)],
                "candidate_status": "MATCHED_CANDIDATE" if candidate else "VISIBLE_NO_CANDIDATE",
                "matched_candidate_id": candidate_id,
                "annotation_confidence": confidence,
                "annotation_basis": "manual_raw_rgb_and_candidate_only_sheet",
            })
            image = cv2.imread(str(FIRST / f"CASE_{case:02d}" / "frames" / f"frame_{frame:06d}.jpg"))
            if image is None:
                raise FileNotFoundError(frame)
            radius = 90
            x0, y0 = max(0, round(xy[0]) - radius), max(0, round(xy[1]) - radius)
            x1, y1 = min(image.shape[1], round(xy[0]) + radius), min(image.shape[0], round(xy[1]) + radius)
            raw_zoom = cv2.resize(image[y0:y1, x0:x1], (360, 360))
            cv2.putText(raw_zoom, f"CASE {case:02d} f{frame} RAW", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        .55, (255, 255, 255), 2, cv2.LINE_AA)
            zooms.append(raw_zoom)
            cv2.circle(image, (round(xy[0]), round(xy[1])), 13, (0, 255, 0), 2)
            cv2.putText(image, f"GT f{frame} {candidate_id or 'NO_CANDIDATE'}", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, (0, 255, 0), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(image, (480, 270)))
        cv2.imwrite(str(overlay_dir / f"CASE_{case:02d}_post_release_gt.jpg"),
                    cv2.vconcat([cv2.hconcat(tiles[:3]), cv2.hconcat(tiles[3:])]))
        cv2.imwrite(str(zoom_dir / f"CASE_{case:02d}_raw.jpg"),
                    cv2.vconcat([cv2.hconcat(zooms[:3]), cv2.hconcat(zooms[3:])]))
        cases.append({
            "case": case,
            "human_release_frame": releases[case],
            "source": "SRC002" if case in {5, 7, 8} else "SRC003" if case == 11 else "SRC005",
            "frames": frames,
        })

    payload = {
        "schema_version": "P_EYE_RECOVERY_V2_POST_RELEASE_BALL_GT_V1",
        "scope": "Burned CLEAN25 failures only; release through release+5.",
        "independence": "Annotated from raw RGB and candidate-only sheets; no TAPNext++ output was shown during labeling.",
        "candidate_semantics": "VISIBLE_NO_CANDIDATE is not tracker failure and must not be coerced to the nearest candidate.",
        "cases": cases,
    }
    path = OUT / "POST_RELEASE_BALL_GT_V1.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# P-EYE Recovery V2 post-release ball GT V1", "",
        "Burned CLEAN25 failures only. Labels were made from raw RGB and candidate-only sheets without TAPNext++ overlays.", "",
        "| Case | Source | Human release | f0..f+5 candidate mapping | Visible-no-candidate |", "|---|---|---:|---|---:|",
    ]
    for item in cases:
        mapping = ", ".join(f"{row['frame']}:{row['matched_candidate_id'] or 'NONE'}" for row in item["frames"])
        missing = sum(row["candidate_status"] == "VISIBLE_NO_CANDIDATE" for row in item["frames"])
        lines.append(f"| {item['case']:02d} | {item['source']} | {item['human_release_frame']} | {mapping} | {missing}/6 |")
    lines += ["", "`NONE` means the true ball is visibly present in the RGB frame but absent from the frozen candidate pool."]
    (OUT / "POST_RELEASE_BALL_GT_V1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(cases), "frames": sum(len(c["frames"]) for c in cases),
                      "visible_no_candidate": sum(f["candidate_status"] == "VISIBLE_NO_CANDIDATE" for c in cases for f in c["frames"])}, indent=2))


if __name__ == "__main__":
    main()
