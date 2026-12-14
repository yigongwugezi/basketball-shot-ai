#!/usr/bin/env python3
"""Prepare and populate a reusable full-source frozen detector cache."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def save(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a reusable P-EYE detector/appearance source cache.")
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--source-video", required=True, type=Path)
    parser.add_argument("--benchmark-id", required=True)
    parser.add_argument("--source-unit", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cache_root, source = args.cache_root.resolve(), args.source_video.resolve()
    status_path, done_path, failed_path = cache_root / "SOURCE_CACHE_STATUS.json", cache_root / "DONE.json", cache_root / "FAILED.json"
    if done_path.exists():
        raise FileExistsError(f"Cache is already complete: {done_path}")
    cache_root.mkdir(parents=True, exist_ok=True)
    state = {"status": "RUNNING", "pid": os.getpid(), "started_at": time.time(), "current_step": "prepare_benchmark", "cache_root": str(cache_root), "source_video": str(source)}
    save(status_path, state)
    try:
        py = sys.executable
        if not (cache_root / "canonical_manifest.json").is_file():
            print("STEP prepare_benchmark", flush=True)
            subprocess.run([py, str(ROOT / "scripts" / "prepare_p_eye_benchmark.py"), "--benchmark", str(cache_root), "--source-video", str(source), "--benchmark-id", args.benchmark_id, "--source-unit", args.source_unit], cwd=ROOT, check=True)
        state["current_step"] = "frozen_detector_and_appearance_cache"
        save(status_path, state)
        print("STEP frozen_detector_and_appearance_cache", flush=True)
        command = [py, str(ROOT / "scripts" / "run_p_eye_frozen_first_pass.py"), "--benchmark", str(cache_root), "--output-dir", str(cache_root / "predictions"), "--device", args.device, "--cache-only"]
        if args.resume:
            command.append("--resume")
        subprocess.run(command, cwd=ROOT, check=True)
        state.update({"status": "SUCCESS", "current_step": "complete", "completed_at": time.time()})
        save(status_path, state)
        save(done_path, state)
    except Exception as error:
        state.update({"status": "FAILED", "error": f"{type(error).__name__}: {error}", "failed_at": time.time()})
        save(status_path, state)
        save(failed_path, state)
        raise


if __name__ == "__main__":
    main()
