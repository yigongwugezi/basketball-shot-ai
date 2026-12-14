#!/usr/bin/env python3
"""Compare saved fixed-protocol observations; render all cases, not a best-case demo."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
BENCH = Path(r"local/data/benchmarks/P-EYE-01")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def counts(rows):
    visible = [r for r in rows if r["visible"]]
    hits = sum(r["proposal_distance_px"] is not None and r["proposal_distance_px"] <= 16 for r in visible)
    return {"frames": len(rows), "visible": len(visible), "hits": hits,
            "argmax_hits": sum(r["distance_px"] <= 16 for r in visible),
            "negative_frames": len(rows) - len(visible),
            "negative_false_outputs": sum(not r["visible"] and bool(r["proposals"]) for r in rows),
            "wrong_proposals": int(sum(sum(np.linalg.norm(np.asarray(p["xy"]) - r["gt_xy"]) > 16
                                          for p in r["proposals"]) if r["visible"] else len(r["proposals"]) for r in rows))}


def image_path(case, frame):
    if case.startswith("CLEAN25_"):
        return BENCH / "CLEAN25_V0" / "P_EYE_FIRST_PASS_V1" / f"CASE_{int(case[-2:]):02d}" / "frames" / f"frame_{frame:06d}.jpg"
    return REPO / "datasets" / "processed" / "yolo_release_ball_v2" / "val" / "images" / f"{case[4:]}__{frame:04d}.jpg"


def panel(frame, row, title):
    canvas = frame.copy()
    if row["visible"]:
        x, y = map(round, row["gt_xy"])
        cv2.drawMarker(canvas, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
    for proposal in row["proposals"]:
        x, y = map(round, proposal["xy"])
        cv2.circle(canvas, (x, y), 12, (0, 170, 255), 2)
    scale = min(560 / canvas.shape[1], 400 / canvas.shape[0])
    resized = cv2.resize(canvas, (round(canvas.shape[1] * scale), round(canvas.shape[0] * scale)))
    tile = np.zeros((460, 560, 3), np.uint8)
    left = (560 - resized.shape[1]) // 2
    tile[40:40 + resized.shape[0], left:left + resized.shape[1]] = resized
    cv2.putText(tile, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    text = f"f{row['frame']} proposals={len(row['proposals'])} max={row['peak_confidence']:.3f}"
    cv2.putText(tile, text, (8, 455), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
    return tile


def detail_panel(frame, row, title):
    """GT-centered review crop only; never fed into inference."""
    x, y = map(round, row["gt_xy"])
    x0, y0 = max(0, x - 64), max(0, y - 64)
    crop = frame[y0:min(frame.shape[0], y + 64), x0:min(frame.shape[1], x + 64)].copy()
    local = {**row, "gt_xy": [x - x0, y - y0],
             "proposals": [{**p, "xy": [p["xy"][0] - x0, p["xy"][1] - y0]} for p in row["proposals"]]}
    return panel(crop, local, title)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trial-label", help="Display label recorded in the report; does not change scoring")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source_manifest, trial_manifest = load(args.baseline / "MANIFEST.json"), load(args.trial / "MANIFEST.json")
    assert source_manifest["status"] == trial_manifest["status"] == "COMPLETE"
    assert source_manifest["protocol"] == trial_manifest["protocol"]
    trial_title = args.trial_label or ("One epoch + original BN stats" if trial_manifest.get("restored_bn_statistics") else "One epoch / same threshold >0.5")
    rows, all_rows = [], {"VAL": [[], []], "CLEAN25": [[], []]}
    clean_labels = {f"CLEAN25_{case['case']:02d}": {r["frame"]: r for r in case["frames"]}
                    for case in load(BENCH / "CLEAN25_V0" / "P_EYE_RECOVERY_V2" / "POST_RELEASE_BALL_GT_V1.json")["cases"]}
    for item in trial_manifest["cases"]:
        assert item["variant"] == "fit"
        case = item["case"]
        baseline = load(args.baseline / f"{case}_fit.json")["rows"]
        trial = load(args.trial / f"{case}_fit.json")["rows"]
        assert [r["frame"] for r in baseline] == [r["frame"] for r in trial]
        assert [(r["gt_xy"], r["visible"]) for r in baseline] == [(r["gt_xy"], r["visible"]) for r in trial]
        split = "VAL" if case.startswith("VAL_") else "CLEAN25"
        for aggregate, values in zip(all_rows[split], (baseline, trial)):
            aggregate.extend(values)
        row = {"case": case, "baseline": counts(baseline), "trial": counts(trial)}
        if case in clean_labels:
            gaps = {frame for frame, label in clean_labels[case].items() if not label.get("matched_candidate_id")}
            row["known_candidate_gap_frames"] = sorted(gaps)
            row["official_qualified_gap_hits"] = [r["frame"] for r in baseline if r["frame"] in gaps
                                                  and r["proposal_distance_px"] is not None and r["proposal_distance_px"] <= 16]
            row["trial_qualified_gap_hits"] = [r["frame"] for r in trial if r["frame"] in gaps
                                               and r["proposal_distance_px"] is not None and r["proposal_distance_px"] <= 16]
        row["repaired_frames"] = [a["frame"] for a, b in zip(baseline, trial) if a["visible"]
                                  and not (a["proposal_distance_px"] is not None and a["proposal_distance_px"] <= 16)
                                  and b["proposal_distance_px"] is not None and b["proposal_distance_px"] <= 16]
        row["regressed_frames"] = [a["frame"] for a, b in zip(baseline, trial) if a["visible"]
                                   and a["proposal_distance_px"] is not None and a["proposal_distance_px"] <= 16
                                   and not (b["proposal_distance_px"] is not None and b["proposal_distance_px"] <= 16)]
        import imageio_ffmpeg
        writer = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1120x460", "-r", "6",
                                   "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                   "-movflags", "+faststart", str(args.output / f"{case}_comparison.mp4")], stdin=subprocess.PIPE)
        snapshots, gap_details = [], []
        for index, (a, b) in enumerate(zip(baseline, trial)):
            frame = cv2.imread(str(image_path(case, a["frame"])))
            if frame is None:
                raise FileNotFoundError(image_path(case, a["frame"]))
            joined = np.hstack([panel(frame, a, "Official / green=GT orange=proposal"),
                                panel(frame, b, trial_title)])
            writer.stdin.write(joined.tobytes())
            if index in {0, len(baseline) // 2, len(baseline) - 1}:
                snapshots.append(joined)
            if a["frame"] in row.get("known_candidate_gap_frames", []):
                gap_details.append(np.hstack([detail_panel(frame, a, "Official / GT-centered review crop"),
                                             detail_panel(frame, b, trial_title)]))
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("Cannot encode comparison video")
        cv2.imwrite(str(args.output / f"{case}_contact.jpg"), np.vstack(snapshots))
        if gap_details:
            cv2.imwrite(str(args.output / f"{case}_gap_detail.jpg"), np.vstack(gap_details))
        rows.append(row)
    payload = {"status": "COMPLETE", "purpose": "detector-domain trial, NOT full V7 identity ablation",
               "protocol": source_manifest["protocol"], "baseline_weight_sha256": source_manifest["sha256"],
               "trial_weight_sha256": trial_manifest["sha256"], "cases": rows,
               "trial_variant": trial_title,
               "summary": {key: {"baseline": counts(value[0]), "trial": counts(value[1])} for key, value in all_rows.items()},
               "limitations": ["Only two validation clips; not a fresh exam", "48 CLEAN25 visible GT frames are burned development",
                               "No ball-size GT: 16px tolerance can exceed ball diameter", "Detector proposals are not trusted shot identity",
                               "Full-clip identity, TEST06/07, and V7 controls are not evaluated by this report"]}
    (args.output / "RESULT.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# WASB one-epoch domain trial", "", "Fixed confidence >0.5, original image-space distance <=16 px, one center output per frame.",
             "Burned development only. This is detection/proposal evidence, not a V7 identity improvement claim.", "",
             "| Case | Visible | Official proposal hits | One epoch hits | Repaired frames | Regressed frames |",
             "|---|---:|---:|---:|---|---|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['baseline']['visible']} | {r['baseline']['hits']} | {r['trial']['hits']} | {r['repaired_frames']} | {r['regressed_frames']} |")
    lines += ["", "Green crosses: existing GT. Orange circles: fixed-threshold proposals, not bounding boxes or TrustedFlight.",
              "Videos are slowed to 6 fps; no inferred points are drawn when confidence is insufficient.", "",
              "## Limits", "", *[f"- {limit}" for limit in payload["limitations"]]]
    (args.output / "RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
