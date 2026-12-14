"""Offline, burned-only WASB supplementation. Plan/inference never read ball GT.

Only short, already-tracked AMBIGUOUS holes can receive point detections.
Original direct observations and track extent are immutable in this experiment.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import torch  # Windows: before sklearn, including transitive imports.
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_wasb_burned_signal import (
    BENCH, EXPANSION, SOURCE_WEIGHT, WASB, OmegaConf, build_model,
    load, save, sha256, prepare, measure,
)
from scripts.run_p_eye_recovery_v3_gap_aware_tapnext_ablation import (
    full_pool, automatic_anchor, build_identity, PreReleaseRescueConfig,
    frozen_release_for_identity, MATCH_RADIUS_DIAMETERS,
)
from scripts.run_p_eye_recovery_sprint_v1 import tf_gate, static_suspect
from scripts.run_p_eye_v7_conservative_arbitration_ablation import direct_goal_contact, semantic_rim_box
from scripts.run_p_eye_v6_goal_reanchor_ablation import flight_intent

CLEAN = BENCH / "CLEAN25_V0"
RECOVERY = CLEAN / "P_EYE_RECOVERY_V3"
WEIGHTS = {
    "official": SOURCE_WEIGHT,
    "ordinary_ft": Path(r"local/data/models/wasb_phone_domain_v1_one_epoch/last.pth.tar"),
    "frozen_bn_ft": Path(r"local/data/models/wasb_phone_domain_v1_frozen_bn_one_epoch/last.pth.tar"),
}
PROTECTED = [ROOT / "backend/p_eye_pre_release_identity_rescue.py",
             ROOT / "backend/p_eye_release_bridge.py",
             ROOT / "scripts/run_p_eye_v7_conservative_arbitration_ablation.py"]


def xy(row):
    return [float(row["center_x_px"]), float(row["center_y_px"])]


def direct(row):
    return str(row.get("observation_type", "")).startswith("OBSERVED_")


def gap_windows(identity):
    """GT-free; at most two missing frames, reusing the existing blink limit."""
    track = {int(r["frame_index"]): r for r in identity.get("track", [])}
    anchors = sorted(f for f, r in track.items() if direct(r))
    result = {}
    for left, right in zip(anchors, anchors[1:]):
        if not 1 < right - left <= 3:
            continue
        if not all(f in track and track[f].get("observation_type") == "AMBIGUOUS"
                   for f in range(left + 1, right)):
            continue
        a, b = track[left], track[right]
        for f in range(left + 1, right):
            t = (f - left) / (right - left)
            size_a, size_b = a.get("apparent_short_side_px"), b.get("apparent_short_side_px")
            if not size_a or not size_b:
                continue
            result[f] = {
                "brackets": [left, right],
                "motion_xy": [(1 - t) * av + t * bv for av, bv in zip(xy(a), xy(b))],
                "tracker_xy": xy(track[f]),
                "radius_px": MATCH_RADIUS_DIAMETERS * ((1 - t) * float(size_a) + t * float(size_b)),
            }
    return result


def supplement(identity, windows, observations, variant):
    changed = copy.deepcopy(identity)
    rows = {int(r["frame_index"]): r for r in changed.get("track", [])}
    decisions = []
    for f, window in windows.items():
        candidates = []
        for index, p in enumerate(observations[f]["proposals"]):
            tracker_distance = math.dist(p["xy"], window["tracker_xy"])
            motion_distance = math.dist(p["xy"], window["motion_xy"])
            if p["confidence"] > .5 and max(tracker_distance, motion_distance) <= window["radius_px"]:
                candidates.append({**p, "index": index, "tracker_distance": tracker_distance,
                                   "motion_distance": motion_distance})
        decision = {"frame": f, **window, "qualified": candidates, "applied": False,
                    "reason": "no_joint_support" if not candidates else "multiple_compatible_proposals"}
        if len(candidates) == 1:
            p = candidates[0]
            old = rows[f]
            if old.get("observation_type") != "AMBIGUOUS":
                raise ValueError("May not overwrite a direct observation")
            old.update({
                "center_x_px": p["xy"][0], "center_y_px": p["xy"][1],
                "observation_id": f"f{f}:wasb_gap:{p['index']}",
                "observation_type": "OBSERVED_LOW_CONF_RESCUED", "bbox_xyxy": None,
                "raw_confidence": p["confidence"], "detector_score": p["confidence"],
                "local_fusion_score": .35 * p["confidence"], "path_conditioned_score": None,
                "forward_support": 0., "backward_support": 0., "is_strong_anchor": False,
                "sources": ["wasb"],
                "evidence": [{"source": "wasb", "variant": variant, "role": "direct_point_no_box"},
                             {"source": "original_track", "role": "indirect_scale_and_correspondence_only"}],
                "x2_3_provenance": {"direct": True, "interpolated": False,
                                    "source": "wasb_full_frame_point_only"},
            })
            decision.update(applied=True, reason="unique_direct_point_with_dual_correspondence")
        decisions.append(decision)
    assert [r["frame_index"] for r in changed.get("track", [])] == [r["frame_index"] for r in identity.get("track", [])]
    old_direct = {int(r["frame_index"]): r for r in identity.get("track", []) if direct(r)}
    assert all(rows[f] == row for f, row in old_direct.items())
    return changed, decisions


def cached_identity(x1, x2, prefix, trace_dir):
    pools = full_pool(x1)
    anchor = automatic_anchor(x1, x2, pools)
    if anchor is None:
        raise RuntimeError(f"Missing saved automatic anchor: {prefix}")
    end = min(max(pools), int(anchor[2]) + round(PreReleaseRescueConfig().search_post_seconds * float(anchor[3])))
    path = trace_dir / f"{prefix}_f{anchor[0]}_to_f{end}.json"
    trace = {int(f): value for f, value in load(path).items() if int(f) <= end}
    identity, _ = build_identity(x1, x2, pools, anchor, trace)
    release, _ = frozen_release_for_identity(identity, x2)
    return identity, release


def plan(output):
    output.mkdir(parents=True, exist_ok=False)
    entries = []

    def add(name, scope, directory, identity, release, accepted=None):
        dest = output / "baseline" / name
        dest.mkdir(parents=True)
        windows = gap_windows(identity)
        save(dest / "IDENTITY.json", identity)
        save(dest / "RELEASE.json", release)
        entries.append({"case": name, "scope": scope, "directory": str(directory),
                        "windows": windows, "a2": tf_gate(identity, release),
                        "accepted": accepted})

    # Membership comes from the frozen published recovery manifest, not a GT query.
    published = load(RECOVERY / "GAP_AWARE_TAPNEXT_BLINK_BRIDGE_REGRESSION_V1.json")
    for row in published["cases"]:
        name = f"CASE_{row['case']:02d}"
        directory = CLEAN / "P_EYE_FIRST_PASS_V1" / name
        identity, release = load(directory / "FIRST_PASS_X1.json"), load(directory / "FIRST_PASS_X2_X2_2.json")
        if row["status"] == "COMPLETED":
            identity, release = cached_identity(identity, release, name, RECOVERY / "tapnext_gap_aware_traces")
            assert release["summary"]["strict_release_frame"] == row["strict_release_frame"]
        assert tf_gate(identity, release) == row["a2_gate"], name
        add(f"CLEAN25_{row['case']:02d}", "CLEAN25", directory, identity, release)
    directory = BENCH / "FRESH_EYE_TEST_06" / "CASE_000_FIRST6S"
    pred = directory / "predictions" / "X2_3_DEV"
    add("TEST06", "TEST", directory, load(pred / "X2_3_RESCUED_IDENTITY.json"), load(pred / "X2_3_RELEASE.json"))
    directory = BENCH / "FRESH_EYE_TEST_07" / "CASE_000_F45_F109"
    pred = directory / "predictions" / "FIRST_PASS_X2_3_A2"
    identity, release = cached_identity(load(pred / "FIRST_PASS_X1.json"), load(pred / "FIRST_PASS_X2_X2_2.json"),
                                        "TEST07", RECOVERY / "test_regression_traces")
    add("TEST07", "TEST", directory, identity, release)
    # Read only case membership here. Expected labels are used separately by score().
    names = {r["case"] for r in load(EXPANSION / "P_EYE_V7_CONSERVATIVE_ARBITRATION_BURNED_EVIDENCE_V3.json")["cases"]}
    seen = set()
    for path in EXPANSION.rglob("V7_CONSERVATIVE_ARBITRATION_ABLATION/RESULT.json"):
        directory = path.parents[2]
        if directory.name not in names:
            continue
        assert directory.name not in seen
        seen.add(directory.name)
        result = load(path)
        add(directory.name, "V7", directory, load(path.parent / "IDENTITY.json"), load(path.parent / "RELEASE.json"),
            result["status"] in {"V6_APPLIED", "V7_BASELINE_PRESERVED"})
    assert seen == names
    manifest = {"status": "PLANNED", "burned_only": True, "ground_truth_used_for_selection": False,
                "policy": "Only existing AMBIGUOUS rows between direct rows, max 2 missing frames; full-frame fit; confidence > .5; unique proposal within 1.5 local diameters of both tracker and original-bracket linear motion; no sequential propagation; no new boxes or strong anchors; A1 negative only; frozen A2; preserve existing V7 admission veto.",
                "offline_context": "WASB +/-1 frame; original right bracket up to +2 frames",
                "weights": {k: {"path": str(v), "sha256": sha256(v)} for k, v in WEIGHTS.items()},
                "protected_sha256": {str(p): sha256(p) for p in PROTECTED}, "cases": entries}
    save(output / "PLAN.json", manifest)
    print(json.dumps({"cases": len(entries), "eligible_gaps": sum(len(e["windows"]) for e in entries),
                      "per_case": {e["case"]: len(e["windows"]) for e in entries if e["windows"]}}), flush=True)


def run(output):
    manifest = load(output / "PLAN.json")
    torch.set_num_threads(4)
    cfg = OmegaConf.load(WASB / "src/configs/model/wasb.yaml")
    model = build_model(OmegaConf.create({"model": cfg}))
    for variant, weight in manifest["weights"].items():
        dest = output / variant
        dest.mkdir(exist_ok=False)
        assert sha256(Path(weight["path"])) == weight["sha256"]
        model.load_state_dict(torch.load(weight["path"], map_location="cpu", weights_only=False)["model_state_dict"])
        model.eval()
        results = []
        for entry in manifest["cases"]:
            name = entry["case"]
            base = output / "baseline" / name
            identity, release = load(base / "IDENTITY.json"), load(base / "RELEASE.json")
            windows = {int(f): w for f, w in entry["windows"].items()}
            observations = {}
            with torch.inference_mode():
                for f in windows:
                    paths = [Path(entry["directory"]) / "frames" / f"frame_{f + d:06d}.jpg" for d in (-1, 0, 1)]
                    images = [cv2.imread(str(p)) for p in paths]
                    if any(im is None for im in images):
                        raise FileNotFoundError(paths)
                    inputs = [prepare(im, "fit") for im in images]
                    heatmap = torch.sigmoid(model(torch.cat([p[0] for p in inputs]).unsqueeze(0))[0])[0, 1].numpy()
                    observations[f] = measure(heatmap, inputs[1][1], images[1].shape)  # No GT.
            changed, decisions = supplement(identity, windows, observations, variant)
            new_release = release
            rollback = None
            if any(d["applied"] for d in decisions):
                try:
                    control, _ = frozen_release_for_identity(identity, release)
                    assert control.get("summary", {}).get("strict_release_frame") == release.get("summary", {}).get("strict_release_frame"), "Decoder-context replay changed baseline release"
                    assert control.get("trusted_flight", {}).get("frames", []) == release.get("trusted_flight", {}).get("frames", []), "Decoder-context replay changed baseline flight"
                    new_release, _ = frozen_release_for_identity(changed, release)
                    if static_suspect(identity, release)[0] or static_suspect(changed, new_release)[0]:
                        rollback = "existing_A1_static_conflict"
                except (ValueError, KeyError) as exc:
                    rollback = f"release_decode_failed: {type(exc).__name__}: {exc}"
            if rollback:
                changed, new_release = identity, release
                for d in decisions:
                    if d["applied"]:
                        d.update(applied=False, reason=rollback)
            gate = tf_gate(changed, new_release)
            # A local point supplement cannot bypass a pre-existing lifecycle/intent veto.
            accepted = (gate["status"] == "AVAILABLE" and entry["accepted"] is not False
                        and new_release.get("trusted_flight", {}).get("status") == "AVAILABLE")
            intent = None
            if entry["scope"] == "V7" and changed != identity:
                hoop = load(Path(entry["directory"]) / "eval/V5_OWLV2_HOOP_STRUCTURE_ABLATION/HOOP.json")
                strict = new_release.get("summary", {}).get("strict_release_frame")
                intent = flight_intent(changed, strict, hoop.get("hoop_xyxy"))
                rim = semantic_rim_box(hoop)
                if strict is not None and rim is not None and direct_goal_contact(changed, strict, rim) is not None:
                    intent = {"status": "SUPPORTED", "reason": "existing_direct_semantic_rim_contact"}
                accepted = accepted and intent["status"] == "SUPPORTED"
            result = {"case": name, "scope": entry["scope"], "eligible": len(windows),
                      "added_frames": [d["frame"] for d in decisions if d["applied"]],
                      "strict_release_frame": new_release.get("summary", {}).get("strict_release_frame"),
                      "a2": gate, "contract_trusted_flight_status": new_release.get("trusted_flight", {}).get("status"),
                      "accepted": accepted, "goal_intent": intent, "baseline_admission_veto_preserved": True,
                      "identity_unchanged": changed == identity, "decisions": decisions}
            case_dest = dest / name
            case_dest.mkdir()
            save(case_dest / "PROPOSALS.json", observations)
            save(case_dest / "IDENTITY.json", changed)
            save(case_dest / "RELEASE.json", new_release)
            save(case_dest / "RESULT.json", result)
            results.append(result)
            print(f"{variant} {name}: gaps={len(windows)} added={result['added_frames']} A2={gate['status']}", flush=True)
        save(dest / "MANIFEST.json", {"status": "COMPLETE", "cases": results})
    assert all(sha256(Path(p)) == value for p, value in manifest["protected_sha256"].items())
    save(output / "INFERENCE_COMPLETE.json", {"status": "COMPLETE", "ground_truth_read_by_inference": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "run"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    {"plan": plan, "run": run}[args.action](args.output)
