"""Combine one-source prediction files without treating missing sources as run."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    names = [f"test_{index}" for index in range(1, 8)]
    combined = {name: [] for name in names}
    seen = set()
    for input_path in args.inputs:
        payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
        if set(payload) != set(names):
            raise ValueError(f"wrong test-source keys: {input_path}")
        active = [name for name, rows in payload.items() if rows]
        if len(active) != 1 or active[0] in seen:
            raise ValueError(f"expected one new active source: {input_path}")
        name = active[0]
        combined[name] = payload[name]
        seen.add(name)
    Path(args.output).write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    print("combined", sorted(seen))


if __name__ == "__main__":
    main()
