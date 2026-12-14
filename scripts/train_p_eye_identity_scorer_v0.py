#!/usr/bin/env python3
"""Train a tiny candidate-ranking baseline on burned, manually matched ball GT.

This is an offline capability diagnostic.  It never edits or calls production X1/A2.
Ground-truth coordinates, case/source identifiers, and release offsets are labels or
metadata only; none are model inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch  # Keep the known Windows DLL import order.


DEFAULT_ROOT = Path(r"local/data/benchmarks/P-EYE-01/CLEAN25_V0")
DEFAULT_OUTPUT = Path(r"local/data/experiments/P-EYE-01/IDENTITY_LEARNING_V0")
FEATURE_NAMES = (
    "raw_confidence",
    "detector_score",
    "forward_support",
    "backward_support",
    "minimum_support",
    "support_asymmetry",
    "log_short_side_px",
    "source_count",
    "detector_rank_fraction",
    "previous_nearest_motion_diameters",
    "next_nearest_motion_diameters",
)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def nearest_motion(candidate: dict, neighbours: list[dict]) -> float:
    if not neighbours:
        return 20.0
    x, y = float(candidate["center_x_px"]), float(candidate["center_y_px"])
    size = max(float(candidate["short_side_px"]), 1.0)
    value = min(
        math.hypot(x - float(other["center_x_px"]), y - float(other["center_y_px"]))
        / max((size + float(other["short_side_px"])) / 2.0, 1.0)
        for other in neighbours
    )
    return min(value, 20.0)


def feature_vector(candidate: dict, frame_candidates: list[dict], previous: list[dict], following: list[dict]) -> list[float]:
    forward = float(candidate.get("forward_support") or 0.0)
    backward = float(candidate.get("backward_support") or 0.0)
    ordered = sorted(frame_candidates, key=lambda row: float(row.get("detector_score") or 0.0), reverse=True)
    rank = next(index for index, row in enumerate(ordered) if row["observation_id"] == candidate["observation_id"])
    return [
        float(candidate.get("raw_confidence") or 0.0),
        float(candidate.get("detector_score") or 0.0),
        forward,
        backward,
        min(forward, backward),
        abs(forward - backward),
        math.log1p(max(float(candidate.get("short_side_px") or 0.0), 0.0)),
        float(len(candidate.get("sources") or [])),
        rank / max(len(ordered) - 1, 1),
        nearest_motion(candidate, previous),
        nearest_motion(candidate, following),
    ]


def manual_labels(root: Path) -> tuple[list[dict], int]:
    paths = (
        root / "P_EYE_RECOVERY_V3" / "PRE_RELEASE_BALL_GT_V1.json",
        root / "P_EYE_RECOVERY_V2" / "POST_RELEASE_BALL_GT_V1.json",
    )
    matched, proposal_gaps = [], 0
    seen = set()
    for path in paths:
        for case in load(path)["cases"]:
            for row in case["frames"]:
                key = (int(case["case"]), int(row["frame"]))
                if key in seen:
                    raise ValueError(f"duplicate manual label: {key}")
                seen.add(key)
                if row.get("matched_candidate_id") is None:
                    proposal_gaps += 1
                    continue
                matched.append({
                    "case": int(case["case"]),
                    "source": case["source"],
                    "frame": int(row["frame"]),
                    "positive_id": row["matched_candidate_id"],
                    "annotation_confidence": row["annotation_confidence"],
                })
    return matched, proposal_gaps


def build_examples(root: Path) -> tuple[list[dict], dict]:
    labels, proposal_gaps = manual_labels(root)
    by_case: dict[int, list[dict]] = {}
    x1_winners: dict[int, dict[int, str]] = {}
    for case in sorted({row["case"] for row in labels}):
        x1 = load(root / "P_EYE_FIRST_PASS_V1" / f"CASE_{case:02d}" / "FIRST_PASS_X1.json")
        by_case[case] = x1["diagnostics"]
        x1_winners[case] = {
            int(row["frame_index"]): row.get("observation_id")
            for row in x1.get("track") or []
        }

    examples = []
    for label in labels:
        diagnostics = {int(row["frame_index"]): row["candidates"] for row in by_case[label["case"]]}
        candidates = diagnostics[label["frame"]]
        ids = [row["observation_id"] for row in candidates]
        if label["positive_id"] not in ids:
            raise ValueError(f"manual candidate missing from X1 diagnostics: {label}")
        features = [
            feature_vector(candidate, candidates, diagnostics.get(label["frame"] - 1, []), diagnostics.get(label["frame"] + 1, []))
            for candidate in candidates
        ]
        examples.append({
            **label,
            "positive_index": ids.index(label["positive_id"]),
            "x1_winner_id": x1_winners[label["case"]].get(label["frame"]),
            "candidate_ids": ids,
            "features": features,
        })
    audit = {
        "manual_visible_frames": len(labels) + proposal_gaps,
        "matched_candidate_frames": len(labels),
        "visible_no_candidate_frames": proposal_gaps,
        "sources": sorted({row["source"] for row in examples}),
        "cases": sorted({row["case"] for row in examples}),
        "candidate_rows": sum(len(row["candidate_ids"]) for row in examples),
    }
    return examples, audit


class IdentityScorer(torch.nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(len(FEATURE_NAMES), width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values).squeeze(-1)


def feature_stats(examples: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    matrix = torch.tensor([feature for row in examples for feature in row["features"]], dtype=torch.float32)
    mean = matrix.mean(dim=0)
    scale = matrix.std(dim=0).clamp_min(1e-6)
    return mean, scale


def train(examples: list[dict], *, seed: int, epochs: int, width: int) -> tuple[IdentityScorer, torch.Tensor, torch.Tensor]:
    random.seed(seed)
    torch.manual_seed(seed)
    mean, scale = feature_stats(examples)
    model = IdentityScorer(width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    for _ in range(epochs):
        order = list(range(len(examples)))
        random.shuffle(order)
        for index in order:
            row = examples[index]
            values = (torch.tensor(row["features"], dtype=torch.float32) - mean) / scale
            scores = model(values)
            loss = torch.nn.functional.cross_entropy(scores.unsqueeze(0), torch.tensor([row["positive_index"]]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    return model, mean, scale


def ranks(examples: list[dict], score_rows) -> list[int]:
    result = []
    for row, scores in zip(examples, score_rows):
        order = sorted(range(len(scores)), key=lambda index: float(scores[index]), reverse=True)
        result.append(order.index(row["positive_index"]) + 1)
    return result


def metrics(values: list[int]) -> dict:
    return {
        "frames": len(values),
        "rank_at_1": sum(rank == 1 for rank in values),
        "rank_at_3": sum(rank <= 3 for rank in values),
        "rank_at_5": sum(rank <= 5 for rank in values),
        "mean_reciprocal_rank": round(sum(1.0 / rank for rank in values) / len(values), 6),
        "mean_rank": round(sum(values) / len(values), 6),
    }


def aggregate_metrics(folds: list[dict], method: str) -> dict:
    rows = [fold["metrics"][method] for fold in folds]
    frames = sum(row["frames"] for row in rows)
    return {
        "frames": frames,
        "rank_at_1": sum(row["rank_at_1"] for row in rows),
        "rank_at_3": sum(row["rank_at_3"] for row in rows),
        "rank_at_5": sum(row["rank_at_5"] for row in rows),
        "mean_reciprocal_rank": round(sum(row["mean_reciprocal_rank"] * row["frames"] for row in rows) / frames, 6),
        "mean_rank": round(sum(row["mean_rank"] * row["frames"] for row in rows) / frames, 6),
    }


def evaluate(model: IdentityScorer, mean: torch.Tensor, scale: torch.Tensor, examples: list[dict]) -> dict:
    with torch.no_grad():
        learned_scores = [
            model((torch.tensor(row["features"], dtype=torch.float32) - mean) / scale).tolist()
            for row in examples
        ]
    detector_scores = [[feature[1] for feature in row["features"]] for row in examples]
    x1_ranks = [
        1 if row["x1_winner_id"] == row["positive_id"] else len(row["candidate_ids"]) + 1
        for row in examples
    ]
    return {
        "detector_score": metrics(ranks(examples, detector_scores)),
        "frozen_x1_frame_hit": metrics(x1_ranks),
        "identity_mlp": metrics(ranks(examples, learned_scores)),
    }


def write_markdown(path: Path, payload: dict) -> None:
    lines = [
        "# P-EYE identity learning V0", "",
        "Burned development diagnostic only. This model is not production eligible and is not integrated into X1 or A2.", "",
        "## Dataset audit", "",
        f"- Manually reviewed visible frames: {payload['dataset']['manual_visible_frames']}",
        f"- Frames with a matched candidate: {payload['dataset']['matched_candidate_frames']}",
        f"- Visible frames with no candidate: {payload['dataset']['visible_no_candidate_frames']}",
        f"- Candidate rows: {payload['dataset']['candidate_rows']}",
        f"- Cases: {', '.join(f'{case:02d}' for case in payload['dataset']['cases'])}", "",
        "## Source-held-out results", "",
        "| Held-out source | Method | Rank@1 | Rank@3 | Rank@5 | MRR |", "|---|---|---:|---:|---:|---:|",
    ]
    for fold in payload["source_held_out"]:
        for method, result in fold["metrics"].items():
            lines.append(f"| {fold['held_out_source']} | {method} | {result['rank_at_1']}/{result['frames']} | {result['rank_at_3']}/{result['frames']} | {result['rank_at_5']}/{result['frames']} | {result['mean_reciprocal_rank']:.3f} |")
    lines += ["", "## Aggregate", "", "| Method | Rank@1 | Rank@3 | Rank@5 | MRR |", "|---|---:|---:|---:|---:|"]
    for method, result in payload["source_held_out_aggregate"].items():
        lines.append(f"| {method} | {result['rank_at_1']}/{result['frames']} | {result['rank_at_3']}/{result['frames']} | {result['rank_at_5']}/{result['frames']} | {result['mean_reciprocal_rank']:.3f} |")
    seed_values = ", ".join(f"seed {row['seed']}: {row['rank_at_1']}/{row['frames']}" for row in payload["source_held_out_seed_sensitivity"])
    lines += ["", f"Five-seed MLP Rank@1: {seed_values}."]
    lines += ["", "## Interpretation", "", payload["interpretation"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=DEFAULT_ROOT, type=Path)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    parser.add_argument("--epochs", default=250, type=int)
    parser.add_argument("--width", default=12, type=int)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()

    examples, audit = build_examples(args.root)
    folds = []
    for source in audit["sources"]:
        training = [row for row in examples if row["source"] != source]
        testing = [row for row in examples if row["source"] == source]
        model, mean, scale = train(training, seed=args.seed, epochs=args.epochs, width=args.width)
        folds.append({"held_out_source": source, "train_frames": len(training), "test_frames": len(testing), "metrics": evaluate(model, mean, scale, testing)})

    model, mean, scale = train(examples, seed=args.seed, epochs=args.epochs, width=args.width)
    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "identity_scorer_v0.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "feature_names": FEATURE_NAMES,
        "feature_mean": mean,
        "feature_scale": scale,
        "width": args.width,
        "training_scope": "burned CLEAN25 failures only",
    }, model_path)
    dataset = {
        "schema_version": "P_EYE_IDENTITY_CANDIDATE_DATASET_V0",
        "scope": "burned CLEAN25 failures; manual candidate matches only",
        "feature_names": FEATURE_NAMES,
        "audit": audit,
        "examples": examples,
    }
    save(args.output / "IDENTITY_CANDIDATE_DATASET_V0.json", dataset)
    aggregate = {
        method: aggregate_metrics(folds, method)
        for method in ("detector_score", "frozen_x1_frame_hit", "identity_mlp")
    }
    seed_sensitivity = []
    for seed in range(5):
        seed_folds = folds if seed == args.seed else []
        if not seed_folds:
            for source in audit["sources"]:
                training = [row for row in examples if row["source"] != source]
                testing = [row for row in examples if row["source"] == source]
                seed_model, seed_mean, seed_scale = train(training, seed=seed, epochs=args.epochs, width=args.width)
                seed_folds.append({"metrics": evaluate(seed_model, seed_mean, seed_scale, testing)})
        seed_sensitivity.append({
            "seed": seed,
            "rank_at_1": aggregate_metrics(seed_folds, "identity_mlp")["rank_at_1"],
            "frames": len(examples),
        })
    report = {
        "schema_version": "P_EYE_IDENTITY_SCORER_V0_REPORT",
        "status": "BURNED_DIAGNOSTIC_NOT_PRODUCTION",
        "production_integrated": False,
        "x1_changed": False,
        "a2_changed": False,
        "ground_truth_used_at_inference": False,
        "forbidden_features": ["case id", "source id", "absolute x/y", "manual release frame/offset", "GT distance"],
        "dataset": audit,
        "training": {"model": "11-input MLP with one ReLU hidden layer", "width": args.width, "epochs": args.epochs, "seed": args.seed, "objective": "per-frame candidate softmax ranking"},
        "source_held_out": folds,
        "source_held_out_aggregate": aggregate,
        "source_held_out_seed_sensitivity": seed_sensitivity,
        "model_artifact": {
            "path": str(model_path),
            "size_bytes": model_path.stat().st_size,
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        },
        "full_burned_training_metrics": evaluate(model, mean, scale, examples),
        "interpretation": "The tiny MLP contains a small transferable ranking signal, but the gain over detector score is marginal and seed-sensitive. The dominant remaining evidence gaps are trajectory-level selection and visible frames with no candidate; do not integrate this checkpoint.",
    }
    save(args.output / "P_EYE_IDENTITY_SCORER_V0_REPORT.json", report)
    write_markdown(args.output / "P_EYE_IDENTITY_SCORER_V0_REPORT.md", report)
    print(json.dumps({"output": str(args.output), "dataset": audit, "folds": folds, "interpretation": report["interpretation"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
