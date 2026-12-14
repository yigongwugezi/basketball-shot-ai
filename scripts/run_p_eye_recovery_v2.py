#!/usr/bin/env python3
"""Burned-set identity-evidence benchmark; never writes frozen first-pass data."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

DATA = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
FIRST = DATA / "P_EYE_FIRST_PASS_V1"
OUT = DATA / "P_EYE_RECOVERY_V2"
FAILURES = {5, 7, 8, 11, 13, 14, 15, 16}
CONTROLS = {1, 6, 9, 17}


def load(path): return json.loads(path.read_text(encoding="utf-8"))
def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def crop(image, x, y, size, context=False):
    radius = max(12, int(size * (5 if context else 2)))
    x0, y0, x1, y1 = max(0, int(x - radius)), max(0, int(y - radius)), min(image.shape[1], int(x + radius)), min(image.shape[0], int(y + radius))
    return image[y0:y1, x0:x1]


def build_dataset():
    manifest = load(DATA / "FROZEN_CLEAN25.json")["cases"]
    cases = {i + 1: row for i, row in enumerate(manifest)}
    attribution = {
        item["case"]: item
        for item in load(DATA / "P_EYE_RECOVERY_SPRINT_V1" / "P_EYE_RECOVERY_ATTRIBUTION_V1.json")["phase0"]
    }
    rows = []
    for case in sorted(FAILURES | CONTROLS):
        directory = FIRST / f"CASE_{case:02d}"
        x1, x2 = load(directory / "FIRST_PASS_X1.json"), load(directory / "FIRST_PASS_X2_X2_2.json")
        rel = {int(r["frame"]): r for r in (x2.get("human_ball_release") or {}).get("contact_state_sequence") or []}
        selected = {int(r["frame_index"]): r.get("observation_id") for r in x1.get("track") or []}
        release = (x2.get("summary") or {}).get("strict_release_frame") or (x2.get("summary") or {}).get("pose_only_release_frame")
        if release is None: continue
        diagnostics = {int(r["frame_index"]): r.get("candidates") or [] for r in x1.get("diagnostics") or []}
        for frame in sorted({max(0, int(release) - 3), int(release), int(release) + 3}):
            wrist = rel.get(frame, {}).get("wrist")
            candidates = diagnostics.get(frame, [])
            if not candidates: continue
            near = None
            if wrist:
                near = min(candidates, key=lambda c: np.hypot(c["center_x_px"] - wrist[0], c["center_y_px"] - wrist[1]) / max(c.get("short_side_px") or 8, 1))
            for candidate in candidates:
                static_evidence = attribution[case].get("static_false_target_evidence")
                label = "AMBIGUOUS"
                if case in FAILURES and candidate.get("observation_id") == selected.get(frame) and candidate is not near:
                    label = "NOT_BALL"
                if near is candidate and frame <= int(release):
                    label = "BALL_CONFIRMED"
                image_path = directory / "frames" / f"frame_{frame:06d}.jpg"
                image = cv2.imread(str(image_path))
                if image is None: continue
                size = float(candidate.get("short_side_px") or 8)
                stem = f"case{case:02d}_f{frame:03d}_{candidate['observation_id'].replace(':', '_')}"
                crop_path, context_path = OUT / "crops" / f"{stem}.jpg", OUT / "context" / f"{stem}.jpg"
                crop_path.parent.mkdir(parents=True, exist_ok=True); context_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(crop_path), crop(image, candidate["center_x_px"], candidate["center_y_px"], size))
                cv2.imwrite(str(context_path), crop(image, candidate["center_x_px"], candidate["center_y_px"], size, True))
                rows.append({"case": case, "source": cases[case]["source_id"], "frame": frame, "candidate_id": candidate["observation_id"], "detector_sources": candidate.get("sources") or [], "center": [candidate["center_x_px"], candidate["center_y_px"]], "short_side_px": size, "detector_confidence": candidate.get("raw_confidence"), "detector_score": candidate.get("detector_score"), "temporal_score": np.mean([candidate.get("forward_support") or 0, candidate.get("backward_support") or 0]), "hand_distance_diameters": None if not wrist else float(np.hypot(candidate["center_x_px"] - wrist[0], candidate["center_y_px"] - wrist[1]) / max(size, 1)), "x1_selected": candidate.get("observation_id") == selected.get(frame), "static_scene_feature": {"is_static_conflict_candidate": bool(static_evidence) and candidate.get("observation_id") == selected.get(frame), "case_static_locus_evidence": static_evidence}, "label": label, "crop_path": str(crop_path), "context_crop_path": str(context_path)})
    return rows


def embed(rows):
    from transformers import AutoImageProcessor, AutoModel
    import torch
    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True)
    model = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).eval()
    valid, images = [], []
    for row in rows:
        image = cv2.imread(row["context_crop_path"])
        if image is not None and image.size:
            valid.append(row); images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    vectors = []
    with torch.inference_mode():
        for begin in range(0, len(images), 16):
            inputs = processor(images=images[begin:begin + 16], return_tensors="pt")
            vectors.append(model(**inputs).last_hidden_state[:, 0].cpu().numpy())
    for row, vector in zip(valid, np.concatenate(vectors)):
        row["dinov2_context_embedding"] = vector.astype(float).tolist()
    return valid


def sheets(rows):
    for case in sorted(FAILURES):
        selected = [row for row in rows if row["case"] == case and row["label"] != "AMBIGUOUS"]
        tiles = []
        for row in selected:
            image = cv2.imread(row["context_crop_path"])
            if image is None: continue
            image = cv2.resize(image, (180, 180))
            cv2.putText(image, f"{row['label']} f{row['frame']}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 0) if row["label"] == "BALL_CONFIRMED" else (0, 0, 255), 1, cv2.LINE_AA)
            tiles.append(image)
        if tiles:
            while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(OUT / "candidate_crop_sheets" / f"CASE_{case:02d}.jpg"), cv2.vconcat([cv2.hconcat(tiles[i:i+4]) for i in range(0, len(tiles), 4)]))


def evaluate(rows):
    # Torch must load before sklearn's native runtime on this Windows host.
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics.pairwise import cosine_similarity
    labelled = [r for r in rows if r["label"] != "AMBIGUOUS"]
    sources = sorted({r["source"] for r in labelled})
    details = []
    for source in sources:
        train = [r for r in labelled if r["source"] != source]
        test = [r for r in rows if r["source"] == source]
        positives = [r["dinov2_context_embedding"] for r in train if r["label"] == "BALL_CONFIRMED"]
        negatives = [r["dinov2_context_embedding"] for r in train if r["label"] == "NOT_BALL"]
        if not positives or not negatives: continue
        pos, neg = np.mean(positives, axis=0), np.mean(negatives, axis=0)
        x = np.array([r["dinov2_context_embedding"] for r in train]); y = np.array([r["label"] == "BALL_CONFIRMED" for r in train])
        head = LogisticRegression(max_iter=200, class_weight="balanced").fit(x, y)
        for row in test:
            vector = np.array(row["dinov2_context_embedding"])[None]
            row.setdefault("scores", {})["prototype_margin"] = float(cosine_similarity(vector, pos[None])[0,0] - cosine_similarity(vector, neg[None])[0,0])
            row["scores"]["linear_ball_probability"] = float(head.predict_proba(vector)[0,1])
        pair = [r for r in test if r["label"] != "AMBIGUOUS"]
        details.append({"held_out_source": source, "labelled_count": len(pair), "prototype_pairwise_accuracy": float(np.mean([(r["scores"]["prototype_margin"] > 0) == (r["label"] == "BALL_CONFIRMED") for r in pair])) if pair else None, "linear_pairwise_accuracy": float(np.mean([(r["scores"]["linear_ball_probability"] >= .5) == (r["label"] == "BALL_CONFIRMED") for r in pair])) if pair else None})
    rankings = []
    groups = defaultdict(list)
    for row in rows:
        if "scores" in row: groups[(row["case"], row["frame"])].append(row)
    for (case, frame), group in groups.items():
        positives = [r for r in group if r["label"] == "BALL_CONFIRMED"]
        if positives:
            ordered = sorted(group, key=lambda r: r["scores"]["prototype_margin"], reverse=True)
            rank = min(ordered.index(r) + 1 for r in positives)
            rankings.append({"case": case, "frame": frame, "source": positives[0]["source"], "rank": rank, "rank1": rank == 1, "rank5": rank <= 5})
    failure_pairs = []
    for (case, frame), group in groups.items():
        positives = [r for r in group if r["label"] == "BALL_CONFIRMED"]
        wrong_winners = [r for r in group if r["label"] == "NOT_BALL"]
        for ball in positives:
            for wrong in wrong_winners:
                failure_pairs.append({"case": case, "frame": frame, "source": ball["source"], "ball_beats_x1_wrong_winner": ball["scores"]["prototype_margin"] > wrong["scores"]["prototype_margin"]})
    return details, rankings, failure_pairs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_dataset()
    dump(OUT / "candidate_level_dataset.json", rows)
    (OUT / "candidate_crop_sheets").mkdir(parents=True, exist_ok=True)
    sheets(rows)
    import platform
    import sys
    import torch
    environment = {"status": "ENVIRONMENT_RECOVERED", "python": sys.version, "architecture": platform.architecture()[0], "torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "system_runtime_modified": False, "isolated_venv_created": False, "resolution": "Load torch before sklearn; sklearn-first import causes WinError 1114 loading c10.dll on this host."}
    visual_error = None
    try:
        rows = embed(rows)
        source_rows, ranks, failure_pairs = evaluate(rows)
    except Exception as error:
        visual_error = f"{type(error).__name__}: {error}"
        source_rows, ranks, failure_pairs = [], [], []
    failure = {case: [r for r in rows if r["case"] == case] for case in sorted(FAILURES)}
    result = {"schema_version": "P_EYE_RECOVERY_V2_IDENTITY_EVIDENCE_V1", "scope": "burned CLEAN25 development only; no frozen first-pass artifact changed", "environment": environment, "dataset": {"candidate_count": len(rows), "labels": {key: sum(row["label"] == key for row in rows) for key in ("BALL_CONFIRMED", "NOT_BALL", "AMBIGUOUS")}, "label_policy": "BALL_CONFIRMED is limited to release-or-earlier hand-supported candidates; NOT_BALL is a known failure's divergent X1 winner; all remaining candidates are AMBIGUOUS."}, "static_scene_feature": {"status": "FEATURE_ONLY", "description": "Frozen V1 repeated-static-locus evidence is retained per candidate as a negative feature only; it never labels or selects identity."}, "visual_ballness": {"status": "NOT_RUN" if visual_error else "COMPLETED", "encoder": "facebook/dinov2-small frozen context-crop CLS embedding", "error": visual_error, "source_holdout": source_rows, "rankings": ranks, "rank1": sum(r["rank1"] for r in ranks), "rank5": sum(r["rank5"] for r in ranks), "rank_denominator": len(ranks), "true_ball_over_x1_wrong_winner": {"correct": sum(p["ball_beats_x1_wrong_winner"] for p in failure_pairs), "denominator": len(failure_pairs), "per_case": {str(case): {"correct": sum(p["ball_beats_x1_wrong_winner"] for p in failure_pairs if p["case"] == case), "denominator": sum(p["case"] == case for p in failure_pairs)} for case in sorted(FAILURES)}}}, "failure_attribution": {str(case): {"candidate_count": len(values), "ball_confirmed": sum(r["label"] == "BALL_CONFIRMED" for r in values), "x1_wrong_winner": sum(r["label"] == "NOT_BALL" for r in values)} for case, values in failure.items()}, "tracker_oracle": {"status": "NOT_RUN", "reason": "Official TAPNext++ source/checkpoint is not present locally and GitHub access failed before download (connection to github.com:443 could not be established). No alternative tracker was run."}}
    dump(OUT / "P_EYE_RECOVERY_V2_IDENTITY_EVIDENCE.json", result)
    lines = ["# P-EYE Recovery V2 identity evidence", "", f"- Environment: {environment['status']} ({environment['torch']}, CUDA={environment['cuda_available']}); no system change or venv.", f"- Candidate rows: {len(rows)}", f"- Labels: {result['dataset']['labels']}", "- Static-scene evidence: FEATURE_ONLY; never a label or identity authority.", f"- Visual Ballness: {result['visual_ballness']['status']}", f"- DINOv2 frozen rank@1/rank@5: {result['visual_ballness']['rank1']}/{result['visual_ballness']['rank_denominator']} / {result['visual_ballness']['rank5']}/{result['visual_ballness']['rank_denominator']}", "", "## Source-held-out visual ballness", "", "| Held-out source | Labels | Prototype accuracy | Linear accuracy |", "|---|---:|---:|---:|"]
    for row in source_rows: lines.append(f"| {row['held_out_source']} | {row['labelled_count']} | {row['prototype_pairwise_accuracy']} | {row['linear_pairwise_accuracy']} |")
    pairwise = result["visual_ballness"]["true_ball_over_x1_wrong_winner"]
    lines += ["", f"True ball > X1 wrong winner (prototype): {pairwise['correct']}/{pairwise['denominator']}", "", "| Failure | rank@1 / rank@5 positives | Ball > wrong winner |", "|---|---:|---:|"]
    for case in sorted(FAILURES):
        case_ranks = [r for r in ranks if r["case"] == case]
        pair = pairwise["per_case"][str(case)]
        lines.append(f"| {case:02d} | {sum(r['rank1'] for r in case_ranks)}/{len(case_ranks)} / {sum(r['rank5'] for r in case_ranks)}/{len(case_ranks)} | {pair['correct']}/{pair['denominator']} |")
    lines += ["", "## Tracker oracle", "", result["tracker_oracle"]["reason"], "", "No production X1 integration is recommended from this burned-set pilot."]
    if visual_error: lines += ["", "## Visual runtime blocker", "", visual_error]
    (OUT / "P_EYE_RECOVERY_V2_IDENTITY_EVIDENCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result["visual_ballness"], indent=2))

if __name__ == "__main__": main()
