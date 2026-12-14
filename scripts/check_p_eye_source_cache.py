#!/usr/bin/env python3
"""Print a compact morning status for a detached P-EYE source-cache run."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def pid_running(pid: int | None) -> bool:
    if not pid:
        return False
    result = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, check=False)
    return str(pid) in result.stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.cache_root.resolve()
    status = load(root / "SOURCE_CACHE_STATUS.json")
    if (root / "DONE.json").is_file():
        label = "SUCCESS"
    elif (root / "FAILED.json").is_file():
        label = "FAILED"
    elif pid_running(status.get("pid")):
        label = "RUNNING"
    else:
        label = status.get("status", "NOT_STARTED")
    candidates = list((root / "predictions" / "candidate_pools").glob("*_appearance_v0.json"))
    print(f"{label}\nPID: {status.get('pid', 'unknown')}\nCurrent step: {status.get('current_step', 'unknown')}")
    print(f"Candidate pools complete: {len(candidates)}/4")
    print(f"DONE: {root / 'DONE.json'}\nFAILED: {root / 'FAILED.json'}")
    log = root / "SOURCE_CACHE_OVERNIGHT_PROCESS.log"
    if log.is_file():
        print(f"Log: {log}\n--- last 30 lines ---")
        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]))


if __name__ == "__main__":
    main()
