"""Score completed, GT-blind gap outputs. Never participates in inference."""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

import torch  # Before downstream imports.
import cv2
import numpy as np
import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.ablate_wasb_identity_gaps import CLEAN, EXPANSION, load, save, direct, xy, tf_gate


def track(path):
    return {int(r["frame_index"]): r for r in load(path).get("track", [])}


def main(output):
    assert load(output / "INFERENCE_COMPLETE.json")["status"] == "COMPLETE"
    plan = load(output / "PLAN.json")
    labels = {f"CLEAN25_{c['case']:02d}": c for c in load(CLEAN / "P_EYE_RECOVERY_V2/POST_RELEASE_BALL_GT_V1.json")["cases"]}
    release_gt = {f"CLEAN25_{i + 1:02d}": r["human_release_reference_frame"] for i, r in enumerate(load(CLEAN / "HUMAN_RELEASE_GT_V1.json")["labels"])}
    v7_gt = {r["case"]: r for r in load(EXPANSION / "P_EYE_V7_CONSERVATIVE_ARBITRATION_BURNED_EVIDENCE_V3.json")["cases"]}
    report = {"scope": "50 burned clips; baseline = saved gap-aware V3 CLEAN25, saved TEST06/07, saved V7 23 clips",
              "scoring_caveat": "Legacy 25/25 excludes frames with no true-ball detector candidate. New dense score includes all 48 visible GT frames in 8 failures. 16 image px is the fixed earlier diagnostic tolerance, not box IoU or proof of physical identity; it may exceed ball diameter. No new whole-clip identity GT.",
              "variants": {}}
    for variant in ["baseline", *plan["weights"]]:
        totals = {"added_frames": 0, "added_gt_scored": 0, "added_gt_correct_16px": 0, "added_unlabeled": 0,
                  "direct_hits_48": 0, "all_six_direct_cases_8": 0, "legacy_candidate_id_matches_37": 0,
                  "clean_release_within_2_25": 0, "clean_a2_available_25": 0,
                  "clean_final_tf_available_25": 0,
                  "clean_control_changes_17": 0, "original_direct_row_changes": 0,
                  "a2_status_changes_50": 0, "v7_positive_accepted_18": 0,
                  "accepted_tf_points_50": 0, "ambiguous_track_points_50": 0,
                  "v7_negative_withheld_5": 0, "v7_release_within_2_18": 0,
                  "tf_available_with_release_window_localization_error_05_07_08": 0,
                  "available_with_direct_gt_gaps_05_07_08": 0}
        cases = []
        for entry in plan["cases"]:
            name = entry["case"]
            dest = output / variant / name
            identity = load(dest / "IDENTITY.json")
            selected = track(dest / "IDENTITY.json")
            original = track(output / "baseline" / name / "IDENTITY.json")
            release = load(dest / "RELEASE.json")
            strict = release.get("summary", {}).get("strict_release_frame")
            gate = tf_gate(identity, release)
            accepted = (gate["status"] == "AVAILABLE" and entry["accepted"] is not False
                        and release.get("trusted_flight", {}).get("status") == "AVAILABLE")
            result = load(dest / "RESULT.json") if variant != "baseline" else {"added_frames": [], "accepted": accepted}
            tf_frames = release.get("trusted_flight", {}).get("frames", []) if result["accepted"] else []
            totals["accepted_tf_points_50"] += len(tf_frames)
            totals["ambiguous_track_points_50"] += sum(r.get("observation_type") == "AMBIGUOUS" for r in selected.values())
            added = result["added_frames"]
            totals["added_frames"] += len(added)
            totals["a2_status_changes_50"] += gate["status"] != entry["a2"]["status"]
            direct_changes = sum(r != selected.get(f) for f, r in original.items() if direct(r))
            totals["original_direct_row_changes"] += direct_changes
            row = {"case": name, "scope": entry["scope"], "eligible_gaps": len(entry["windows"]),
                   "added_frames": added, "a2": gate["status"], "accepted": result["accepted"],
                   "strict_release": strict, "identity_unchanged": selected == original,
                   "qualified_tf_frames": tf_frames,
                   "original_direct_row_changes": direct_changes, "gt_points": []}
            if name in labels:
                for label in labels[name]["frames"]:
                    f = label["frame"]
                    observed = f in selected and direct(selected[f])
                    distance = math.dist(xy(selected[f]), label["center_xy"]) if observed else None
                    hit = distance is not None and distance <= 16
                    row["gt_points"].append({"frame": f, "direct": observed, "distance_px": distance,
                                              "correct_16px": hit, "wasb_added": f in added})
                    totals["direct_hits_48"] += hit
                    if label.get("matched_candidate_id"):
                        totals["legacy_candidate_id_matches_37"] += selected.get(f, {}).get("observation_id") == label["matched_candidate_id"]
                    if f in added:
                        totals["added_gt_scored"] += 1
                        totals["added_gt_correct_16px"] += hit
                row["direct_hits_of_6"] = sum(p["correct_16px"] for p in row["gt_points"])
                totals["all_six_direct_cases_8"] += row["direct_hits_of_6"] == 6
                if name in {"CLEAN25_05", "CLEAN25_07", "CLEAN25_08"} and gate["status"] == "AVAILABLE":
                    totals["tf_available_with_release_window_localization_error_05_07_08"] += any(p["direct"] and not p["correct_16px"] for p in row["gt_points"])
                    totals["available_with_direct_gt_gaps_05_07_08"] += any(not p["direct"] for p in row["gt_points"])
            totals["added_unlabeled"] += len(added) - sum(p["wasb_added"] for p in row["gt_points"])
            if entry["scope"] == "CLEAN25":
                totals["clean_release_within_2_25"] += strict is not None and abs(strict - release_gt[name]) <= 2
                totals["clean_a2_available_25"] += gate["status"] == "AVAILABLE"
                totals["clean_final_tf_available_25"] += result["accepted"]
                totals["clean_control_changes_17"] += name not in labels and selected != original
            if entry["scope"] == "V7":
                gt = v7_gt[name]
                positive = gt["expected_positive"]
                totals["v7_positive_accepted_18"] += positive and result["accepted"]
                totals["v7_negative_withheld_5"] += not positive and not result["accepted"]
                totals["v7_release_within_2_18"] += positive and strict is not None and abs(strict - gt["release_gt"]) <= 2
            if entry["scope"] == "TEST":
                row["last_selected_frame"] = max(selected, default=None)
                row["prior_direct_x2_3_rescue_count"] = len(identity.get("x2_3_identity_rescue", {}).get("rescued_frames", []))
            cases.append(row)
        report["variants"][variant] = {"totals": totals, "cases": cases}
    save(output / "SCORES.json", report)
    render(output, plan, labels)
    detail_review(output, plan)
    lines = [f"# WASB GT-blind short-gap supplementation — {output.name}", "", report["scope"], "", report["scoring_caveat"], "",
             "| Metric | Existing system | + official | + ordinary FT | + frozen-BN FT |", "|---|---:|---:|---:|---:|"]
    for metric in report["variants"]["baseline"]["totals"]:
        lines.append("| " + metric + " | " + " | ".join(str(v["totals"][metric]) for v in report["variants"].values()) + " |")
    lines += ["", "## Eight failures: directly observed GT hits / 6", "", "| Case | Existing | Official | Ordinary FT | Frozen-BN FT |", "|---|---:|---:|---:|---:|"]
    for name in labels:
        values = [next(r for r in v["cases"] if r["case"] == name)["direct_hits_of_6"] for v in report["variants"].values()]
        lines.append("| " + name + " | " + " | ".join(map(str, values)) + " |")
    lines += ["", "No production promotion. No fresh exam, GT edits, threshold changes or Phase B commit.",
              "TF-available with a release-window localization error is not automatically a wrong-object TrustedFlight: the error can precede the flight interval. This audit cannot certify whole-clip False TF = 0. CASE07 f39 is 41.0255 px away from the independent ball GT in every condition, despite the legacy case-level pass.",
              "Unchanged TEST06/07 are structural no-ops under this rule, not new evidence that all difficult sequences are solved.",
              "V7 18/18 and negative 5/5 are event/release acceptance results, not dense full-trajectory localization accuracy.",
              "All eligible frames were inferred before scoring. GT influences review overlays only. Review video runs at 6 fps and includes only the local gap windows."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({k: v["totals"] for k, v in report["variants"].items()})


def render(output, plan, labels):
    """All eligible clips, no favorable-example filtering; fixed image-space overlays."""
    review = output / "review"
    review.mkdir(exist_ok=True)
    for entry in plan["cases"]:
        if not entry["windows"]:
            continue
        name = entry["case"]
        variants = ["baseline", *plan["weights"]]
        tracks = {v: track(output / v / name / "IDENTITY.json") for v in variants}
        gt = {r["frame"]: r["center_xy"] for r in labels.get(name, {}).get("frames", [])}
        frames = sorted({f for w in entry["windows"].values() for f in range(w["brackets"][0], w["brackets"][1] + 1)})
        video = review / f"{name}.mp4"
        writer = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1120x840", "-r", "6", "-i", "pipe:0",
                                   "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)], stdin=subprocess.PIPE)
        for f in frames:
            image = cv2.imread(str(Path(entry["directory"]) / "frames" / f"frame_{f:06d}.jpg"))
            if image is None:
                raise FileNotFoundError((name, f))
            tiles = []
            for v in variants:
                panel = image.copy()
                point = tracks[v].get(f)
                if point:
                    center = tuple(map(round, xy(point)))
                    color = (0, 180, 255) if direct(point) else (255, 0, 255)
                    cv2.circle(panel, center, 9, color, 2)
                if f in gt:
                    cv2.drawMarker(panel, tuple(map(round, gt[f])), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
                scale = min(560 / panel.shape[1], 355 / panel.shape[0])
                resized = cv2.resize(panel, (round(panel.shape[1] * scale), round(panel.shape[0] * scale)))
                tile = np.zeros((420, 560, 3), np.uint8)
                tile[40:40 + resized.shape[0], :resized.shape[1]] = resized
                cv2.putText(tile, f"{v} f{f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                cv2.putText(tile, "green=GT orange=direct pink=AMBIGUOUS", (8, 411), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
                tiles.append(tile)
            joined = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
            writer.stdin.write(joined.tobytes())
            if any(str(tracks[v].get(f, {}).get("observation_id", "")).startswith(f"f{f}:wasb_gap:") for v in variants):
                cv2.imwrite(str(review / f"{name}_f{f}.jpg"), joined)
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError(f"Video encoding failed: {video}")
        cap = cv2.VideoCapture(str(video))
        count = 0
        while cap.read()[0]:
            count += 1
        cap.release()
        assert count == len(frames), (video, count, len(frames))


def detail_review(output, plan):
    """Prediction-centered RAW crops, review only; these are not independent GT."""
    review = output / "review"
    score = load(output / "SCORES.json")
    for entry in plan["cases"]:
        name = entry["case"]
        points = {}
        for variant in plan["weights"]:
            result = load(output / variant / name / "RESULT.json")
            rows = track(output / variant / name / "IDENTITY.json")
            for f in result["added_frames"]:
                points[f] = xy(rows[f])
        # Include independently scored pre-existing localization failures, not as an algorithm exception.
        old = next(r for r in score["variants"]["baseline"]["cases"] if r["case"] == name)
        rows = track(output / "baseline" / name / "IDENTITY.json")
        for r in old["gt_points"]:
            if r["direct"] and not r["correct_16px"]:
                points[r["frame"]] = xy(rows[r["frame"]])
        for center_f, center in points.items():
            tiles = []
            for f in range(center_f - 2, center_f + 3):
                im = cv2.imread(str(Path(entry["directory"]) / "frames" / f"frame_{f:06d}.jpg"))
                if im is None:
                    raise FileNotFoundError((name, f))
                x0, y0 = max(0, round(center[0]) - 64), max(0, round(center[1]) - 64)
                crop = im[y0:min(im.shape[0], y0 + 128), x0:min(im.shape[1], x0 + 128)]
                tile = np.zeros((430, 384, 3), np.uint8)
                tile[35:419] = cv2.resize(crop, (384, 384), interpolation=cv2.INTER_NEAREST)
                cv2.putText(tile, f"RAW f{f} origin {x0},{y0}", (5, 23), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1)
                tiles.append(tile)
            cv2.imwrite(str(review / f"{name}_f{center_f}_RAW_DETAIL.png"), np.hstack(tiles))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
