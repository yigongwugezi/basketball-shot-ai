import argparse
import hashlib
import json
from pathlib import Path


def summarize(errors):
    return {
        "events": len(errors),
        "success_le16": sum(error <= 16.0 for error in errors) / len(errors),
        "mean_error": sum(errors) / len(errors),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    rows = json.loads(raw)["event_rows"]

    schemes = {
        "teacher_only": [row["frozen_verifier_teacher_only"] for row in rows],
        "always_expanded": [row["frozen_verifier"] for row in rows],
        "perfect_all_wrong_gate_with_frozen_expanded_verifier": [
            row["frozen_verifier"]
            if row["both_teachers_failed_gt16"]
            else row["frozen_verifier_teacher_only"]
            for row in rows
        ],
        "per_event_oracle_gate_between_frozen_outputs": [
            min(row["frozen_verifier"], row["frozen_verifier_teacher_only"])
            for row in rows
        ],
        "perfect_all_wrong_gate_with_expanded_oracle": [
            row["expanded_oracle"]
            if row["both_teachers_failed_gt16"]
            else row["frozen_verifier_teacher_only"]
            for row in rows
        ],
    }
    result = {
        "status": "EXPLORATORY_CEILINGS_ON_FROZEN_OBSERVED_EVENTS",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "schemes": {name: summarize(errors) for name, errors in schemes.items()},
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
