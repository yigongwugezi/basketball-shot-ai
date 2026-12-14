"""Exploratory leave-one-match ranking of frozen multi-hypothesis candidates."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from evaluate_residual_counterfactual_blend import aurc
from experiment_natural_spatial_leave_one_match import SEEDS
from experiment_tristate_spatial_evidence import UnfactorizedWide


def candidate_rows(rows):
    output = []
    for row_id, row in enumerate(rows):
        seen = set()
        for key in ("raw_top10_argmax_xy", "counterfactual_top10_argmax_xy",
                    "tta_top10_argmax_xy"):
            for xy in row[key][:5]:
                point = tuple(xy)
                if point in seen:
                    continue
                seen.add(point)
                correct = bool(row["visible"] and np.linalg.norm(
                    np.asarray(point) - np.asarray(row["gt_xy"])) <= 10)
                output.append({"row": row_id, "video": row["video"], "frame": row["frame"],
                               "xy": point, "correct": correct})
    return output


def extract_patches(candidates):
    patches, metadata = [], []
    for video in sorted({item["video"] for item in candidates}):
        by_frame = {}
        for item in candidates:
            if item["video"] == video:
                by_frame.setdefault(item["frame"], []).append(item)
        cap = cv2.VideoCapture(video)
        ok, current = cap.read()
        if not ok:
            raise RuntimeError(video)
        previous, frame = current, 0
        while True:
            ok, following = cap.read()
            if not ok:
                following = current
            for item in by_frame.get(frame, []):
                patch = np.concatenate([cv2.getRectSubPix(image, (25, 25), item["xy"])
                                        for image in (previous, current, following)], axis=2)
                patches.append(patch.transpose(2, 0, 1))
                metadata.append(item)
            if not ok:
                break
            previous, current = current, following
            frame += 1
        cap.release()
    assert len(patches) == len(candidates)
    return torch.from_numpy(np.asarray(patches)), metadata


def train(images, labels, seed, device):
    torch.manual_seed(seed)
    network = UnfactorizedWide().to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    positive_weight = torch.tensor([float((labels == 0).sum() / (labels == 1).sum())],
                                   device=device)
    for _ in range(5):
        for ids in torch.randperm(len(labels)).split(128):
            logits = network(images[ids].to(device).float().div_(255))
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels[ids].to(device), pos_weight=positive_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return network.eval()


def predict(network, images, device):
    values = []
    with torch.inference_mode():
        for batch in images.split(256):
            values.append(network(batch.to(device).float().div_(255)).sigmoid().cpu())
    return torch.cat(values).numpy()


def evaluate(rows, metadata, values, held):
    row_scores, row_success = {}, {}
    for index, item in enumerate(metadata):
        if rows[item["row"]]["game"] != held:
            continue
        if item["row"] not in row_scores or values[index] > row_scores[item["row"]]:
            row_scores[item["row"]] = float(values[index])
            row_success[item["row"]] = item["correct"]
    ids = [i for i, row in enumerate(rows) if row["game"] == held]
    raw_truth = np.asarray([rows[i]["safe"] for i in ids], dtype=int)
    raw_scores = np.asarray([rows[i]["heatmap_max"] for i in ids])
    ranked_truth = np.asarray([row_success[i] for i in ids], dtype=int)
    ranked_scores = np.asarray([row_scores[i] for i in ids])
    raw_value, ranked_value = aurc(raw_truth, raw_scores), aurc(ranked_truth, ranked_scores)
    return {"samples": len(ids), "raw_safe": int(raw_truth.sum()),
            "ranker_safe": int(ranked_truth.sum()), "raw_aurc": raw_value,
            "ranker_aurc": ranked_value, "delta": ranked_value - raw_value}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = json.loads(args.features.read_text(encoding="utf-8"))["results"]
    images, metadata = extract_patches(candidate_rows(rows))
    labels = torch.tensor([item["correct"] for item in metadata], dtype=torch.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    matches = sorted({row["game"] for row in rows})
    result = {"protocol": "EXPLORATORY_NULL_AWARE_CANDIDATE_RANKER_FREEZE_2026-09-28.json",
              "candidates": len(metadata), "positive_candidates": int(labels.sum()),
              "folds": {}}
    for held in matches:
        train_ids = np.asarray([i for i, item in enumerate(metadata)
                                if rows[item["row"]]["game"] != held])
        runs = [predict(train(images[train_ids], labels[train_ids], seed, device), images, device)
                for seed in SEEDS]
        result["folds"][held] = evaluate(rows, metadata, np.mean(runs, 0), held)
        print(json.dumps({"completed_fold": held, **result["folds"][held]}), flush=True)
    deltas = [result["folds"][match]["delta"] for match in matches]
    result["macro"] = {"delta": float(np.mean(deltas)),
                       "matches_improved": f"{sum(value < 0 for value in deltas)}/4",
                       "raw_safe": sum(result["folds"][match]["raw_safe"] for match in matches),
                       "ranker_safe": sum(result["folds"][match]["ranker_safe"] for match in matches)}
    result["decision"] = ("PROMISING" if result["macro"]["delta"] < 0
                           and result["macro"]["matches_improved"] in ("3/4", "4/4")
                           else "NOT_PROMISING")
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
