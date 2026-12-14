#!/usr/bin/env python3
"""Reject source leakage before reporting a P-EYE neural train/test result.

Manifest format: {"cases": [{"case_id": str, "split": "train"|"val"|"test",
"parent_video_id": str, "session_id": str, "shooter_id": str}, ...]}.
IDs must describe the original recording and real capture session, not clip paths.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


GROUP_FIELDS = ("parent_video_id", "session_id", "shooter_id")
SPLITS = {"train", "val", "test"}


def check(cases: list[dict]) -> list[str]:
    problems = []
    seen = set()
    groups = {field: defaultdict(set) for field in GROUP_FIELDS}
    split_counts = defaultdict(int)
    for row in cases:
        case_id = row.get("case_id")
        split = row.get("split")
        if not isinstance(case_id, str) or not case_id.strip():
            problems.append("case without a case_id")
        elif case_id in seen:
            problems.append(f"duplicate case_id: {case_id}")
        else:
            seen.add(case_id)
        if split not in SPLITS:
            problems.append(f"{case_id}: invalid split {split!r}")
            continue
        split_counts[split] += 1
        for field in GROUP_FIELDS:
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"{case_id}: missing {field}")
            else:
                groups[field][value].add(split)
    if not split_counts["train"] or not split_counts["test"]:
        problems.append("both train and test cases are required")
    for field, values in groups.items():
        for value, splits in values.items():
            if len(splits) > 1:
                problems.append(f"{field} {value!r} crosses splits: {', '.join(sorted(splits))}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        parser.error("manifest must contain a cases list")
    problems = check(data["cases"])
    print(json.dumps({"status": "BLOCKED" if problems else "SOURCE_SPLIT_CHECK_PASSED",
                      "cases": len(data["cases"]), "problems": problems}, ensure_ascii=False, indent=2))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
