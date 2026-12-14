#!/usr/bin/env python3
"""Write the official-method audit and identity-chain evidence handoff."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def best(candidates: list[dict], view: str) -> dict | None:
    eligible = [{"view": view, **item} for item in candidates if item["in_gate"]]
    return max(eligible, key=lambda item: item["confidence"], default=None)


def candidate(method: str, item: dict | None, prior: list[float], diameter: float, **extra) -> dict:
    if item is None:
        base = {"method": method, "emitted": False, "center_xy": None, "confidence": 0.0,
                "confidence_semantics": "detector confidence", "tube_distance_d": None, "inside_1p5d": False}
    else:
        distance_d = math.dist(item["center_xy"], prior) / diameter
        base = {"method": method, "emitted": True, "center_xy": item["center_xy"],
                "confidence": item["confidence"], "confidence_semantics": "detector confidence",
                "tube_distance_d": round(distance_d, 4), "inside_1p5d": distance_d <= 1.5,
                "view": item["view"]}
    return {**base, **extra}


def write_audit(output: Path, tot: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    methods = [
        {"method": "TOTNet", "publication": "CVIU 2026, 104657", "official": "https://github.com/AugustRushG/TOTNet",
         "checkpoint": "official tennis checkpoint available", "input": "5 RGB frames, 288x512; last-frame mode can use t-4..t",
         "cpu": f"works via small CPU wrapper; median {tot['result']['cpu_latency_ms']['median']:.1f} ms/clip locally",
         "domain": "tennis/badminton/table tennis", "direct_usability": "NO",
         "reason": f"zero-shot {tot['result']['top1_within_1d']}/{tot['result']['visible_frames']} within 1D, all hits from one source; always emits on absence"},
        {"method": "TrackNetV4", "publication": "ICASSP 2025", "official": "https://github.com/TrackNetV4/TrackNetV4",
         "checkpoint": "documented result-table download targets are '#' placeholders", "input": "3 consecutive RGB frames, 512x288; 3 heatmaps",
         "cpu": "TensorFlow/Keras path; no official checkpoint to benchmark", "domain": "tennis/badminton", "direct_usability": "NO_CHECKPOINT",
         "reason": "useful motion-attention heatmap control design, not a fair zero-shot runnable control"},
        {"method": "What Players Do With the Ball", "publication": "CVPR 2016", "official": "https://openaccess.thecvf.com/content_cvpr_2016/papers/Maksai_What_Players_Do_CVPR_2016_paper.pdf",
         "checkpoint": "not a released phone-RGB inference model", "input": "offline 3D ball candidates, player tracks, interaction/visibility states, calibration",
         "cpu": "global mixed-integer optimization; migration would be a redesign", "domain": "multi-player basketball/volleyball/soccer", "direct_usability": "NO",
         "reason": "mechanism map only; global future-aware MIP is incompatible with the desired causal 2D phone pipeline"},
        {"method": "DeepSport / DeepSportLab", "publication": "dataset + multi-task sports perception", "official": "https://github.com/gabriel-vanzandycke/deepsport",
         "checkpoint": "no clear official ready-to-run pretrained checkpoint", "input": "high-resolution fixed calibrated arena imagery; pose/masks/ball labels",
         "cpu": "training/evaluation stack, not a bounded CPU drop-in", "domain": "multi-player Keemotion basketball arenas", "direct_usability": "NO",
         "reason": "valuable future training/pretraining data; strong camera/task/domain mismatch for current single-person phone shots"},
    ]
    save(output / "METHOD_AUDIT.json", {"schema_version": "P_EYE_TEMPORAL_SPORT_METHOD_AUDIT_V3", "methods": methods,
                                         "pilot": tot["result"], "decision": "NO_PAPER_MODEL_INTEGRATION"})
    lines = ["# Official temporal sports-method audit V3", "", "Decision: **no paper model is directly usable in the current production path**. TOTNet alone qualified for a fair bounded zero-shot pilot; it failed cross-source and CPU requirements.", "",
             "| Method | Official artifact | Input / checkpoint | Direct usability |", "|---|---|---|---|"]
    for item in methods:
        lines.append(f"| {item['method']} | {item['publication']} | {item['input']}; {item['checkpoint']} | **{item['direct_usability']}** — {item['reason']} |")
    lines += ["", "## Paper relevance versus current usability", "",
              "TOTNet and TrackNetV4 validate short temporal heatmaps as a useful control family. That does not make their racket-sport models basketball detectors. DeepSport supplies unusually relevant basketball supervision, but its fixed, calibrated, multi-player arena domain and multi-task stack are unlike one-person handheld phone clips. The 2016 MIP paper is a reasoning reference, not reusable software.", "",
              "## MIP mechanism map without recreating the MIP", "",
              "| 2016 mechanism | P-EYE counterpart | Boundary |", "|---|---|---|",
              "| Interaction state: flight / possession / rolling | Human-Ball contact, separation and lifecycle states | Keep local and event-conditioned; no global state solve |",
              "| Player-possession constraints | A1/current-shooter wrist-ball anchor | Single-person 2D proxy; A1 remains a negative conflict veto |",
              "| Visibility / occlusion state | weak-observation state plus temporal tube | Preserve explicit absence/uncertainty; do not force a point |",
              "| First/second-order motion physics | event-chain continuity, acceleration and teleport veto | Conservative veto only, not trajectory invention |",
              "| Globally optimal MIP | local evidence arbitration | Causal online interface; frozen A2 qualification remains separate |", "",
              "## Migration verdict", "",
              f"TOTNet produced {tot['result']['top1_within_1d']}/{tot['result']['visible_frames']} visible top-1 hits, all in one of five sources, with median {tot['result']['median_error_diameters']:.3f}D error and {tot['result']['cpu_latency_ms']['median']:.1f} ms CPU latency. Its softmax peak is not a detector confidence and it emitted a point on both invisible frames. Stop here: retain the causal five-frame/visibility ideas, not the checkpoint."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save(output / "ARTIFACT_HASHES.json", {str(path.relative_to(output)): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                                             for path in sorted(output.rglob("*")) if path.is_file() and path.name != "ARTIFACT_HASHES.json"})


def write_handoff(output: Path, photo: dict, tot: dict, gt_rows: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    gt = {row["annotation_id"]: row for row in gt_rows}
    tot_rows = {row["annotation_id"]: row for row in tot["result"]["rows"]}
    fixed_frames = {row["annotation_id"]: row for row in photo["strategies"]["fixed_contrast"]["frames"]}
    photo_rows = []
    for row in load(Path(photo["_sealed_path"]))["rows"]:
        prior, diameter = row["prior_xy"], float(row["system_diameter_px"])
        raw = best(row["views"]["raw"], "raw")
        contrast = best(row["views"]["contrast_1p25"], "contrast_1p25")
        selected = max((x for x in (raw, contrast) if x), key=lambda x: x["confidence"], default=None)
        zdc = best(row["views"]["zero_dce_pp"], "zero_dce_pp")
        tr = tot_rows[row["annotation_id"]]
        tdist = math.dist(tr["center_xy"], prior) / diameter
        truth = gt[row["annotation_id"]]
        fixed_eval = fixed_frames.get(row["annotation_id"])
        evidence = [
            candidate("fixed_raw_plus_local_contrast", selected, prior, diameter,
                      causal_operator=True, causal_replay_verified=False, oracle_only=False,
                      chain_eligible="SHADOW_ONLY_IF_CONFIDENCE_GTE_0.01",
                      offline_evaluation=None if fixed_eval is None else {"selected_true_within_1d": fixed_eval["selected_true"]}),
            candidate("zero_dce_pp", zdc, prior, diameter, causal_operator=True, causal_replay_verified=False,
                      oracle_only=False, chain_eligible=False,
                      offline_evaluation={"pilot_net_gain": 0}),
            {"method": "totnet_tennis_zero_shot", "emitted": True, "center_xy": tr["center_xy"],
             "confidence": tr["peak_probability"], "confidence_semantics": "uncalibrated spatial softmax peak; not detector confidence",
             "tube_distance_d": round(tdist, 4), "inside_1p5d": tdist <= 1.5,
             "causal_operator": True, "causal_replay_verified": True, "oracle_only": False,
             "chain_eligible": False,
             "offline_evaluation": {"ball_visible": truth["ball_visible"], "within_1d": tr.get("within_1d"),
                                    "error_diameters": tr.get("error_diameters")}},
        ]
        photo_rows.append({"annotation_id": row["annotation_id"], "case": row["case"], "frame": row["frame"],
                           "source_group": truth["source_group"], "system_prior_xy": prior,
                           "system_diameter_px": diameter, "production_state": row["production_state"],
                           "evidence": evidence})
    support = {
        "fixed_raw_plus_local_contrast": {"visible_hits_at_0.01": photo["strategies"]["fixed_contrast"]["selected_true_at_0.01"],
                                           "visible_total": 23, "sources_with_any_strategy_hit": 4,
                                           "net_new_hits_over_raw": 4, "sources_with_net_new_hits": 3, "sources_total": 5,
                                           "status": "multi-source shadow candidate; not qualified"},
        "zero_dce_pp": {"visible_hits_at_0.01": photo["strategies"]["zero_dce_pp_pilot"]["selected_true_at_0.01"],
                         "net_gain_over_raw": 0, "status": "reject"},
        "totnet_tennis_zero_shot": {"top1_within_1d": tot["result"]["top1_within_1d"], "visible_total": 23,
                                      "sources_with_hits": 1, "sources_total": 5, "status": "reject"},
    }
    interface = {
        "name": "EventConditionedPhysicalIdentityEvidenceV1", "mode": "read_only_research_handoff",
        "required_fields": ["annotation_id", "frame", "source_group", "system_prior_xy", "system_diameter_px", "production_state", "evidence"],
        "evidence_required_fields": ["method", "emitted", "center_xy", "confidence", "confidence_semantics", "tube_distance_d", "inside_1p5d", "causal_operator", "causal_replay_verified", "oracle_only", "chain_eligible"],
        "consumer_rules": ["Never compare TOTNet softmax peak to detector confidence thresholds.",
                           "Never expose offline_evaluation to runtime identity arbitration.",
                           "Reject evidence outside the temporal tube before identity/physics scoring.",
                           "Treat fixed contrast as shadow-only until fresh causal non-burned qualification.",
                           "Use event state and physics only as conservative evidence/vetoes; do not synthesize identity."],
    }
    payload = {"schema_version": "P_EYE_EVENT_CONDITIONED_PHYSICAL_IDENTITY_HANDOFF_V1",
               "scope": "burned audit evidence; no production integration", "stable_interface": interface,
               "cross_source_support": support, "frames": photo_rows}
    save(output / "HANDOFF.json", payload)
    save(output / "INTERFACE_SCHEMA.json", interface)
    with (output / "FRAME_EVIDENCE.jsonl").open("w", encoding="utf-8") as handle:
        for row in photo_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    lines = ["# Event-Conditioned Physical Identity Chain handoff", "", "Status: **READ-ONLY RESEARCH HANDOFF — DO NOT INTEGRATE**", "",
             "The stable interface is `HANDOFF.json`; streaming consumers may use one object per line from `FRAME_EVIDENCE.jsonl`. Runtime consumers must ignore every `offline_evaluation` field.", "",
             "| Evidence | Confidence meaning | Causal usability | Cross-source support | Chain disposition |", "|---|---|---|---|---|",
             "| fixed raw + local contrast | detector confidence | operator causal; archived prior replay not certified causal | 8/23 hits across 4/5 sources; 4 net-new hits across 3/5 | shadow-only after >=.01 and 1.5D gate |",
             "| Zero-DCE++ | detector confidence after enhanced view | operator causal; archived prior replay not certified causal | no net gain over raw | reject |",
             f"| TOTNet tennis | uncalibrated spatial softmax peak | t-4..t causal input verified | {tot['result']['top1_within_1d']}/23 hits, 1/5 sources | reject |", "",
             "Each of the 25 frame rows carries the system temporal prior, diameter, event state, candidate coordinates, confidence semantics, distance to the 1.5D tube, causal flags, oracle/evaluation separation, and chain eligibility."]
    (output / "HANDOFF.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save(output / "ARTIFACT_HASHES.json", {str(path.relative_to(output)): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                                             for path in sorted(output.rglob("*")) if path.is_file() and path.name != "ARTIFACT_HASHES.json"})


def self_test() -> None:
    item = candidate("x", {"center_xy": [3, 4], "confidence": .2, "view": "x"}, [0, 0], 5)
    assert item["tube_distance_d"] == 1 and item["inside_1p5d"] is True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--photometric", type=Path)
    parser.add_argument("--totnet", type=Path)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--handoff-output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not all((args.photometric, args.totnet, args.gt, args.audit_output, args.handoff_output)):
        parser.error("all paths are required")
    else:
        photo = load(args.photometric / "RESULTS.json")
        photo["_sealed_path"] = str(args.photometric / "SEALED_INFERENCE.json")
        write_audit(args.audit_output, load(args.totnet / "RESULTS.json"))
        write_handoff(args.handoff_output, photo, load(args.totnet / "RESULTS.json"), load(args.gt))
