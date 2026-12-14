#!/usr/bin/env python3
"""Bounded CPU-only zero-shot audit of the official TOTNet tennis checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import time
import types
import urllib.request
from collections import defaultdict
from pathlib import Path

import torch  # Must precede packages that may load sklearn DLLs on this host.
import cv2
import numpy as np


class EasyDict(dict):
    """Minimal safe compatibility type for legacy checkpoint metadata."""


EasyDict.__module__ = "easydict"
_easydict_module = types.ModuleType("easydict")
_easydict_module.EasyDict = EasyDict
sys.modules.setdefault("easydict", _easydict_module)


MODEL_URL = "https://raw.githubusercontent.com/AugustRushG/TOTNet/main/src/model/TOTNet.py"
WEIGHT_URL = (
    "https://raw.githubusercontent.com/AugustRushG/TOTNet/main/weights/"
    "TOTNet_Tennis_%285%29_%28288%2C512%29_30epochs_Occl%280.25%29_"
    "WBCE%5B1%2C2%2C3%2C3%5D_bs8_ch64/"
    "TOTNet_Tennis_%285%29_%28288%2C512%29_30epochs_Occl%280.25%29_"
    "WBCE%5B1%2C2%2C3%2C3%5D_bs8_ch64_best.pth"
)
INPUT_HW = (288, 512)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def fetch(url: str, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "P-EYE-official-method-audit"})
        with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
    return {"url": url, "bytes": path.stat().st_size, "sha256": sha256(path)}


def load_model(model_path: Path, weight_path: Path):
    spec = importlib.util.spec_from_file_location("official_totnet", model_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    model = module.TemporalConvNet(input_shape=INPUT_HW, spatial_channels=64, num_frames=5).cpu().eval()
    # The official legacy checkpoint pickles EasyDict metadata in a form the 2.6
    # weights-only unpickler cannot reconstruct. The file is fetched from the
    # declared official URL and hashed before this narrowly scoped load.
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    checkpoint = {key.removeprefix("module."): value for key, value in checkpoint.items()}
    model.load_state_dict(checkpoint, strict=True)
    return model


def clip_tensor(paths: list[Path]) -> tuple[torch.Tensor, tuple[int, int]]:
    frames = []
    original_hw = None
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(path)
        original_hw = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (INPUT_HW[1], INPUT_HW[0])), cv2.COLOR_BGR2RGB)
        frames.append(((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(frames))[None], original_hw


def infer(model, tensor: torch.Tensor, original_hw: tuple[int, int]) -> dict:
    started = time.perf_counter()
    with torch.inference_mode():
        heatmap = model(tensor)[0]
    latency_ms = (time.perf_counter() - started) * 1000
    index = int(torch.argmax(heatmap).item())
    y, x = divmod(index, INPUT_HW[1])
    height, width = original_hw
    peak = float(heatmap[index].item())
    return {
        "center_xy": [(x + 0.5) * width / INPUT_HW[1], (y + 0.5) * height / INPUT_HW[0]],
        "peak_probability": peak,
        "latency_ms": round(latency_ms, 3),
    }


def score(rows: list[dict], truth: dict[str, dict]) -> dict:
    by_source = defaultdict(lambda: {"visible": 0, "within_1d": 0, "within_2d": 0})
    errors, visible, hit1, hit2, invisible = [], 0, 0, 0, 0
    scored = []
    for row in rows:
        gt = truth[row["annotation_id"]]
        item = {**row, "source_group": gt["source_group"], "ball_visible": gt["ball_visible"]}
        if gt["ball_visible"] is True:
            diameter = float(gt["gt_apparent_diameter_px"])
            error = math.dist(row["center_xy"], gt["gt_center_xy"])
            ratio = error / diameter
            item.update({"gt_center_xy": gt["gt_center_xy"], "gt_diameter_px": diameter,
                         "error_px": round(error, 3), "error_diameters": round(ratio, 3),
                         "within_1d": ratio <= 1, "within_2d": ratio <= 2})
            visible += 1
            hit1 += ratio <= 1
            hit2 += ratio <= 2
            errors.append(ratio)
            source = by_source[gt["source_group"]]
            source["visible"] += 1
            source["within_1d"] += ratio <= 1
            source["within_2d"] += ratio <= 2
        else:
            invisible += 1
            item["false_point_on_invisible"] = True
        scored.append(item)
    latencies = [row["latency_ms"] for row in rows]
    return {
        "visible_frames": visible, "invisible_frames": invisible,
        "top1_within_1d": hit1, "top1_within_2d": hit2,
        "false_points_on_invisible": invisible,
        "median_error_diameters": round(statistics.median(errors), 3),
        "cpu_latency_ms": {"median": round(statistics.median(latencies), 3),
                           "p95": round(percentile(latencies, .95), 3)},
        "by_source": dict(sorted(by_source.items())), "rows": scored,
    }


def render(output: Path, result: dict) -> None:
    canvas = np.full((430, 1060, 3), 248, np.uint8)
    cv2.putText(canvas, "TOTNet official tennis checkpoint: zero-shot phone-shot audit", (28, 48),
                cv2.FONT_HERSHEY_SIMPLEX, .72, (20, 20, 20), 2)
    cv2.putText(canvas, "Top-1 localization (no detector confidence threshold)", (28, 83),
                cv2.FONT_HERSHEY_SIMPLEX, .52, (70, 70, 70), 1)
    metrics = [("within 1 diameter", result["top1_within_1d"]),
               ("within 2 diameters", result["top1_within_2d"])]
    for i, (label, count) in enumerate(metrics):
        y = 145 + i * 70
        cv2.putText(canvas, label, (28, y), cv2.FONT_HERSHEY_SIMPLEX, .58, (20, 20, 20), 1)
        cv2.rectangle(canvas, (280, y - 25), (280 + round(560 * count / result["visible_frames"]), y),
                      (190, 90, 20), -1)
        cv2.putText(canvas, f"{count}/{result['visible_frames']}", (860, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .58, (20, 20, 20), 1)
    cv2.putText(canvas, f"Median CPU: {result['cpu_latency_ms']['median']:.1f} ms/5-frame clip", (28, 315),
                cv2.FONT_HERSHEY_SIMPLEX, .58, (20, 20, 20), 1)
    cv2.putText(canvas, f"Invisible frames always emit a point: {result['false_points_on_invisible']}/{result['invisible_frames']}",
                (28, 355), cv2.FONT_HERSHEY_SIMPLEX, .58, (20, 20, 20), 1)
    cv2.putText(canvas, "Decision: mechanism reference only; no integration", (28, 405),
                cv2.FONT_HERSHEY_SIMPLEX, .66, (20, 20, 180), 2)
    cv2.imwrite(str(output / "TOTNET_V3_SUMMARY.png"), canvas)


def main(pack: Path, source: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if (output / "RESULTS.json").exists():
        raise FileExistsError(f"completed output already exists: {output}")
    predeclaration = {
        "schema_version": "P_EYE_TOTNET_ZERO_SHOT_V3_PREDECLARATION",
        "scope": "burned WEAK_OBSERVATION_GT_PACK_V2 only; no production mutation or qualification claim",
        "model": "official TOTNet tennis 5-frame 288x512 ch64 checkpoint",
        "protocol": "five current/past RGB frames ending at t; top-1 heatmap argmax; CPU only",
        "future_frames": False, "ground_truth_opened_during_inference": False,
        "comparability_limit": "softmax heatmap peak is not a calibrated detector confidence",
    }
    save(output / "PREDECLARATION.json", predeclaration)
    third_party = output / "third_party" / "TOTNet"
    official = {
        "TOTNet.py": fetch(MODEL_URL, third_party / "TOTNet.py"),
        "tennis_best.pth": fetch(WEIGHT_URL, third_party / "tennis_best.pth"),
    }
    model = load_model(third_party / "TOTNet.py", third_party / "tennis_best.pth")
    manifest = load(pack / "MANIFEST.json")
    plan = {row["case"]: row for row in load(source / "PLAN.json")["cases"]}
    samples = [{"annotation_id": f"{case['case']}__f{int(frame):06d}", "case": case["case"], "frame": int(frame)}
               for case in manifest["cases"] for frame in case["frames"]]
    rows = []
    for index, sample in enumerate(samples, 1):
        frame_dir = Path(plan[sample["case"]]["directory"]) / "frames"
        indices = [max(0, sample["frame"] - offset) for offset in (4, 3, 2, 1, 0)]
        paths = [frame_dir / f"frame_{frame:06d}.jpg" for frame in indices]
        tensor, original_hw = clip_tensor(paths)
        row = {**sample, "input_frames": indices, **infer(model, tensor, original_hw)}
        rows.append(row)
        print(f"[{index:02d}/{len(samples)}] {sample['annotation_id']} {row['latency_ms']:.1f} ms", flush=True)
    save(output / "SEALED_INFERENCE.json", {
        "schema_version": "P_EYE_TOTNET_ZERO_SHOT_V3_SEALED_INFERENCE", "gt_loaded": False,
        "official_artifacts": official, "rows": rows,
    })
    truth = {row["annotation_id"]: row for row in load(pack / "VERIFIED_GT.json")}
    result = score(rows, truth)
    payload = {"schema_version": "P_EYE_TOTNET_ZERO_SHOT_V3", "predeclaration": predeclaration,
               "official_artifacts": official, "result": result,
               "decision": "MECHANISM_REFERENCE_ONLY_NO_INTEGRATION"}
    save(output / "RESULTS.json", payload)
    lines = ["# TOTNet zero-shot temporal control V3", "", "Decision: **MECHANISM REFERENCE ONLY — NO INTEGRATION**", "",
             "This is a fair causal-input pilot of the official tennis checkpoint on the burned weak pack. It is not a detector-confidence comparison: TOTNet emits one normalized heatmap and has no calibrated absence threshold.", "",
             f"- Top-1 within 1D: {result['top1_within_1d']}/{result['visible_frames']}",
             f"- Top-1 within 2D: {result['top1_within_2d']}/{result['visible_frames']}",
             f"- Median error: {result['median_error_diameters']:.3f}D",
             f"- False points on invisible frames: {result['false_points_on_invisible']}/{result['invisible_frames']}",
             f"- CPU latency: median {result['cpu_latency_ms']['median']:.1f} ms, p95 {result['cpu_latency_ms']['p95']:.1f} ms per five-frame clip", "",
             "The architecture is useful evidence for short causal temporal heatmaps and explicit visibility handling, but the released racket-sport checkpoint is not directly suitable for single-person phone-shot basketball."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render(output, result)
    save(output / "ARTIFACT_HASHES.json", {str(path.relative_to(output)): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                                             for path in sorted(output.rglob("*")) if path.is_file() and path.name != "ARTIFACT_HASHES.json"})
    print(json.dumps({key: result[key] for key in ("visible_frames", "top1_within_1d", "top1_within_2d", "median_error_diameters", "false_points_on_invisible", "cpu_latency_ms")}, indent=2))


def self_test() -> None:
    assert INPUT_HW == (288, 512)
    assert percentile([1, 2, 3, 4], .95) == 4
    synthetic = np.zeros((2, 4, 3), np.float32)
    assert ((synthetic - MEAN) / STD).shape == (2, 4, 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not all((args.pack, args.source, args.output)):
        parser.error("--pack, --source and --output are required")
    else:
        main(args.pack, args.source, args.output)
