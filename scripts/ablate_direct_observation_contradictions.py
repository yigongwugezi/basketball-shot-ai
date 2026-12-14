"""Burned-only veto/replacement of isolated weak direct-observation spikes.

Planning and inference never read ball GT. Frozen thresholds are reused.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import torch  # Windows DLL order.
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.ablate_wasb_identity_gaps import (
    WEIGHTS, WASB, CLEAN, EXPANSION, OmegaConf, build_model, load, save, sha256, prepare, measure,
    frozen_release_for_identity, tf_gate, static_suspect, MATCH_RADIUS_DIAMETERS,
    direct, xy,
)

SOURCE = Path(r"local/data/experiments/EYE_EVENT_IDENTITY_V1/WASB_IDENTITY_GAP_ABLATION_V2")
LOW_DIRECT_CONFIDENCE = .15  # Existing frozen A2 evidence threshold.
MIN_AGREEMENT = math.exp(-MATCH_RADIUS_DIAMETERS / 2)  # Existing distance kernel at 1.5 diameters.


def tracker_evidence(row):
    return next((e for e in row.get("evidence", []) if e.get("source") == "tapnext_auto_anchor"), None)


def contradiction_plan(identity, release):
    """Find isolated weak spikes only inside the frozen release/TrustedFlight windows."""
    rows = {int(r["frame_index"]): r for r in identity.get("track", [])}
    epoch = release.get("release_epoch", {})
    lower, upper = epoch.get("lower_frame"), epoch.get("upper_frame")
    eligible = set(release.get("trusted_flight", {}).get("frames", []))
    if lower is not None and upper is not None:
        eligible.update(range(int(lower), int(upper) + 1))
    result = {}
    for frame, row in rows.items():
        before, after = rows.get(frame - 1), rows.get(frame + 1)
        evidence = tracker_evidence(row)
        neighbor_evidence = [tracker_evidence(before or {}), tracker_evidence(after or {})]
        if (
            frame not in eligible or not direct(row) or row.get("is_strong_anchor")
            or float(row.get("raw_confidence") or 0) >= LOW_DIRECT_CONFIDENCE
            or not before or not after or not direct(before) or not direct(after)
            or evidence is None or any(item is None for item in neighbor_evidence)
            or float(evidence.get("agreement") or 0) >= MIN_AGREEMENT
            or float(evidence.get("direct_motion_agreement") or 0) >= MIN_AGREEMENT
            or any(float(item.get("agreement") or 0) < MIN_AGREEMENT for item in neighbor_evidence)
        ):
            continue
        motion = [(a + b) / 2 for a, b in zip(xy(before), xy(after))]
        diameter = max(float(row.get("apparent_short_side_px") or 1), 1.)
        disagreement = math.dist(xy(row), motion)
        if disagreement <= MATCH_RADIUS_DIAMETERS * diameter:
            continue
        result[frame] = {
            "motion_xy": motion, "radius_px": MATCH_RADIUS_DIAMETERS * diameter,
            "original_xy": xy(row), "original_id": row.get("observation_id"),
            "raw_confidence": float(row.get("raw_confidence") or 0),
            "tracker_agreement": float(evidence["agreement"]),
            "direct_motion_agreement": float(evidence["direct_motion_agreement"]),
            "interpolation_disagreement_diameters": disagreement / diameter,
            "neighbor_frames": [frame - 1, frame + 1],
        }
    return result


def demote(identity, planned):
    changed = copy.deepcopy(identity)
    rows = {int(r["frame_index"]): r for r in changed.get("track", [])}
    for frame, reason in planned.items():
        row = rows[frame]
        original = {key: row.get(key) for key in ("observation_id", "observation_type", "raw_confidence",
                                                   "detector_score", "local_fusion_score", "sources")}
        row.update({
            "observation_type": "AMBIGUOUS", "observation_id": f"{row['observation_id']}:contradiction_veto",
            "raw_confidence": 0., "detector_score": 0., "local_fusion_score": 0.,
            "forward_support": 0., "backward_support": 0., "is_strong_anchor": False,
            "evidence": [*row.get("evidence", []), {"source": "direct_observation_contradiction_v1",
                         "role": "negative_evidence_demoted_to_ambiguous", "original": original, **reason}],
            "x2_3_provenance": {"direct": False, "interpolated": False,
                                "source": "direct_observation_contradiction_v1"},
        })
    return changed


def replace(identity, planned, observations, variant):
    changed = demote(identity, planned)
    rows = {int(r["frame_index"]): r for r in changed.get("track", [])}
    decisions = []
    for frame, reason in planned.items():
        candidates = []
        for index, proposal in enumerate(observations[frame]["proposals"]):
            distance = math.dist(proposal["xy"], reason["motion_xy"])
            if proposal["confidence"] > .5 and distance <= reason["radius_px"]:
                candidates.append({**proposal, "index": index, "motion_distance_px": distance})
        decision = {"frame": frame, "qualified": candidates, "restored": False,
                    "reason": "no_unique_direct_alternative"}
        if len(candidates) == 1:
            proposal = candidates[0]
            rows[frame].update({
                "center_x_px": proposal["xy"][0], "center_y_px": proposal["xy"][1],
                "observation_type": "OBSERVED_LOW_CONF_RESCUED",
                "observation_id": f"f{frame}:wasb_contradiction:{proposal['index']}",
                "raw_confidence": proposal["confidence"], "detector_score": proposal["confidence"],
                "local_fusion_score": .35 * proposal["confidence"], "sources": ["wasb"],
                "evidence": [*rows[frame]["evidence"], {"source": "wasb", "variant": variant,
                             "role": "direct_point_restored_after_independent_contradiction_veto"}],
                "x2_3_provenance": {"direct": True, "interpolated": False,
                                    "source": "wasb_full_frame_point_plus_bracket_motion"},
            })
            decision.update(restored=True, reason="unique_wasb_point_matches_bracket_motion")
        decisions.append(decision)
    return changed, decisions


def decode(identity, baseline_release):
    replay, _ = frozen_release_for_identity(identity, baseline_release)
    return replay


def plan(output):
    output.mkdir(parents=True, exist_ok=False)
    source_plan = load(SOURCE / "PLAN.json")
    entries = []
    for entry in source_plan["cases"]:
        name = entry["case"]
        identity = load(SOURCE / "ordinary_ft" / name / "IDENTITY.json")
        release = load(SOURCE / "ordinary_ft" / name / "RELEASE.json")
        planned = contradiction_plan(identity, release)
        dest = output / "baseline" / name
        dest.mkdir(parents=True)
        save(dest / "IDENTITY.json", identity)
        save(dest / "RELEASE.json", release)
        entries.append({**entry, "contradictions": planned,
                        "source_accepted": load(SOURCE / "ordinary_ft" / name / "RESULT.json")["accepted"]})
    manifest = {
        "status": "PLANNED", "source": str(SOURCE), "ground_truth_used_for_planning": False,
        "policy": {
            "scope": "isolated single-frame direct observations only",
            "state_scope": "frozen ReleaseEpoch union frozen TrustedFlight frames; post-flight goal-contact motion is excluded",
            "weak_direct": f"raw confidence < {LOW_DIRECT_CONFIDENCE}, reusing frozen A2",
            "contradiction": f"TAPNext and forward-motion agreement each below {MIN_AGREEMENT:.6f}; midpoint disagreement > {MATCH_RADIUS_DIAMETERS} diameters",
            "neighbors": f"immediate direct neighbors each have TAPNext agreement >= {MIN_AGREEMENT:.6f}",
            "action": "demote to AMBIGUOUS; optional direct restoration requires one WASB >.5 point within the same 1.5-diameter midpoint radius",
            "no_new_track_extent": True, "a1_negative_only": True, "a2_final": True,
        },
        "weights": {name: {"path": str(path), "sha256": sha256(path)} for name, path in WEIGHTS.items()},
        "cases": entries,
    }
    save(output / "PLAN.json", manifest)
    print(json.dumps({"cases": len(entries), "contradictions": sum(len(e["contradictions"]) for e in entries),
                      "targets": {e["case"]: list(e["contradictions"]) for e in entries if e["contradictions"]}}, indent=2))


def run(output):
    manifest = load(output / "PLAN.json")
    torch.set_num_threads(4)
    cfg = OmegaConf.load(WASB / "src/configs/model/wasb.yaml")
    model = build_model(OmegaConf.create({"model": cfg}))
    conditions = ["demote_only", *manifest["weights"]]
    for condition in conditions:
        dest = output / condition
        dest.mkdir(exist_ok=False)
        if condition != "demote_only":
            weight = manifest["weights"][condition]
            assert sha256(Path(weight["path"])) == weight["sha256"]
            model.load_state_dict(torch.load(weight["path"], map_location="cpu", weights_only=False)["model_state_dict"])
            model.eval()
        results = []
        for entry in manifest["cases"]:
            name = entry["case"]
            base = output / "baseline" / name
            identity, release = load(base / "IDENTITY.json"), load(base / "RELEASE.json")
            planned = {int(f): value for f, value in entry["contradictions"].items()}
            observations = {}
            if condition != "demote_only":
                with torch.inference_mode():
                    for frame in planned:
                        paths = [Path(entry["directory"]) / "frames" / f"frame_{frame + d:06d}.jpg" for d in (-1, 0, 1)]
                        images = [cv2.imread(str(path)) for path in paths]
                        if any(image is None for image in images):
                            raise FileNotFoundError(paths)
                        inputs = [prepare(image, "fit") for image in images]
                        heatmap = torch.sigmoid(model(torch.cat([item[0] for item in inputs]).unsqueeze(0))[0])[0, 1].numpy()
                        observations[frame] = measure(heatmap, inputs[1][1], images[1].shape)
                changed, decisions = replace(identity, planned, observations, condition)
            else:
                changed, decisions = demote(identity, planned), [{"frame": f, "restored": False, "reason": "demote_only"} for f in planned]
            new_release = release if not planned else decode(changed, release)
            static = static_suspect(changed, new_release)[0]
            gate = tf_gate(changed, new_release)
            accepted = (entry["source_accepted"] and not static and gate["status"] == "AVAILABLE"
                        and new_release.get("trusted_flight", {}).get("status") == "AVAILABLE")
            case_dest = dest / name
            case_dest.mkdir()
            save(case_dest / "IDENTITY.json", changed)
            save(case_dest / "RELEASE.json", new_release)
            save(case_dest / "PROPOSALS.json", observations)
            result = {"case": name, "scope": entry["scope"], "targets": list(planned),
                      "demoted": [f for f in planned if not direct({int(r['frame_index']): r for r in changed['track']}[f])],
                      "restored": [d["frame"] for d in decisions if d["restored"]],
                      "strict_release_frame": new_release.get("summary", {}).get("strict_release_frame"),
                      "trusted_flight_frames": new_release.get("trusted_flight", {}).get("frames", []),
                      "a2": gate, "static_conflict": static, "accepted": accepted, "decisions": decisions}
            save(case_dest / "RESULT.json", result)
            results.append(result)
            if planned:
                print(condition, name, result["demoted"], result["restored"], gate["status"], flush=True)
        save(dest / "MANIFEST.json", {"status": "COMPLETE", "cases": results})
    save(output / "INFERENCE_COMPLETE.json", {"status": "COMPLETE", "ground_truth_read": False})


def score(output):
    """GT is first read here, after PLAN and INFERENCE_COMPLETE exist."""
    assert load(output / "INFERENCE_COMPLETE.json")["status"] == "COMPLETE"
    manifest = load(output / "PLAN.json")
    post_gt = {f"CLEAN25_{case['case']:02d}": case for case in load(CLEAN / "P_EYE_RECOVERY_V2/POST_RELEASE_BALL_GT_V1.json")["cases"]}
    release_gt = {f"CLEAN25_{index + 1:02d}": row["human_release_reference_frame"]
                  for index, row in enumerate(load(CLEAN / "HUMAN_RELEASE_GT_V1.json")["labels"])}
    v7_gt = {row["case"]: row for row in load(EXPANSION / "P_EYE_V7_CONSERVATIVE_ARBITRATION_BURNED_EVIDENCE_V3.json")["cases"]}
    conditions = ["baseline", "demote_only", *manifest["weights"]]
    report = {"scope": "50 burned clips; GT read only after all condition outputs completed",
              "metric": "direct center within 16 original-image pixels on the existing 48-frame independent GT; 16 px is a prior diagnostic tolerance, not box IoU",
              "conditions": {}}
    for condition in conditions:
        totals = {"demoted": 0, "restored": 0, "gt_direct_correct_48": 0, "gt_direct_wrong_48": 0,
                  "gt_ambiguous_or_missing_48": 0, "all_six_correct_cases_8": 0,
                  "release_within_2_25": 0, "a2_available_25": 0, "final_tf_available_25": 0,
                  "control_identity_changes_17": 0, "v7_positive_accepted_18": 0,
                  "v7_negative_withheld_5": 0, "test06_changed": 0, "test07_changed": 0}
        cases = []
        for entry in manifest["cases"]:
            name = entry["case"]
            path = output / condition / name if condition != "baseline" else output / "baseline" / name
            identity, release = load(path / "IDENTITY.json"), load(path / "RELEASE.json")
            original = load(output / "baseline" / name / "IDENTITY.json")
            result = load(path / "RESULT.json") if condition != "baseline" else {
                "demoted": [], "restored": [], "accepted": entry["source_accepted"]}
            selected = {int(row["frame_index"]): row for row in identity.get("track", [])}
            gate = tf_gate(identity, release)
            strict = release.get("summary", {}).get("strict_release_frame")
            row = {"case": name, "scope": entry["scope"], "targets": list(entry["contradictions"]),
                   "demoted": result["demoted"], "restored": result["restored"], "strict_release": strict,
                   "a2": gate["status"], "accepted": result["accepted"], "gt": []}
            totals["demoted"] += len(result["demoted"])
            totals["restored"] += len(result["restored"])
            if name in post_gt:
                for label in post_gt[name]["frames"]:
                    frame = int(label["frame"])
                    observed = frame in selected and direct(selected[frame])
                    distance = math.dist(xy(selected[frame]), label["center_xy"]) if observed else None
                    status = "CORRECT" if distance is not None and distance <= 16 else ("WRONG_DIRECT" if distance is not None else "AMBIGUOUS_OR_MISSING")
                    totals["gt_direct_correct_48"] += status == "CORRECT"
                    totals["gt_direct_wrong_48"] += status == "WRONG_DIRECT"
                    totals["gt_ambiguous_or_missing_48"] += status == "AMBIGUOUS_OR_MISSING"
                    row["gt"].append({"frame": frame, "status": status, "distance_px": distance})
                totals["all_six_correct_cases_8"] += all(item["status"] == "CORRECT" for item in row["gt"])
            if entry["scope"] == "CLEAN25":
                totals["release_within_2_25"] += strict is not None and abs(strict - release_gt[name]) <= 2
                totals["a2_available_25"] += gate["status"] == "AVAILABLE"
                totals["final_tf_available_25"] += result["accepted"]
                totals["control_identity_changes_17"] += name not in post_gt and identity != original
            elif entry["scope"] == "V7":
                positive = v7_gt[name]["expected_positive"]
                totals["v7_positive_accepted_18"] += positive and result["accepted"]
                totals["v7_negative_withheld_5"] += not positive and not result["accepted"]
            elif name == "TEST06":
                totals["test06_changed"] += identity != original
                row["direct_x2_3_rescue_frames"] = len(identity.get("x2_3_identity_rescue", {}).get("rescued_frames", []))
            elif name == "TEST07":
                totals["test07_changed"] += identity != original
                row["last_track_frame"] = max(selected, default=None)
            cases.append(row)
        report["conditions"][condition] = {"totals": totals, "cases": cases}
    save(output / "SCORES.json", report)
    lines = [f"# Direct-observation contradiction ablation — {output.name}", "", report["scope"], "", report["metric"], "",
             "| Metric | Current V2 | Demote only | + official | + ordinary FT | + frozen-BN FT |", "|---|---:|---:|---:|---:|---:|"]
    for metric in report["conditions"]["baseline"]["totals"]:
        lines.append(f"| {metric} | " + " | ".join(str(value["totals"][metric]) for value in report["conditions"].values()) + " |")
    target_rows = []
    for condition, value in report["conditions"].items():
        for row in value["cases"]:
            if row["targets"]:
                target_rows.append({"condition": condition, **row})
    lines += ["", "## Target details", "", "```json", json.dumps(target_rows, ensure_ascii=False, indent=2), "```", "",
              "No production change, fresh exam, GT edit, source/case exception or threshold search. CASE15 f76 has no independent GT and is not counted as a correctness gain."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render_targets(output, manifest)
    print(json.dumps({condition: value["totals"] for condition, value in report["conditions"].items()}, indent=2))


def render_targets(output, manifest):
    review = output / "review"
    review.mkdir(exist_ok=True)
    conditions = ["baseline", "demote_only", "ordinary_ft"]
    for entry in manifest["cases"]:
        for target in map(int, entry["contradictions"]):
            strips = []
            for condition in conditions:
                path = output / condition / entry["case"] if condition != "baseline" else output / "baseline" / entry["case"]
                selected = {int(row["frame_index"]): row for row in load(path / "IDENTITY.json")["track"]}
                tiles = []
                for frame in range(target - 2, target + 3):
                    image = cv2.imread(str(Path(entry["directory"]) / "frames" / f"frame_{frame:06d}.jpg"))
                    if image is None:
                        raise FileNotFoundError((entry["case"], frame))
                    point = selected.get(frame)
                    if point:
                        color = (0, 170, 255) if direct(point) else (255, 0, 255)
                        cv2.circle(image, tuple(map(round, xy(point))), 10, color, 2)
                    scale = min(320 / image.shape[1], 180 / image.shape[0])
                    resized = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
                    tile = cv2.copyMakeBorder(resized, 28, 4, 0, 0, cv2.BORDER_CONSTANT)
                    cv2.putText(tile, f"{condition} f{frame}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
                    tiles.append(tile)
                strips.append(cv2.hconcat(tiles))
            cv2.imwrite(str(review / f"{entry['case']}_f{target}.jpg"), cv2.vconcat(strips))




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("plan", "run", "score"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    {"plan": plan, "run": run, "score": score}[args.action](args.output)
