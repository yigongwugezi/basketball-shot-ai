"""Fetch one preregistered public test rally from each unseen match prefix."""

import json

import fetch_rv_dark_holdout as base


NAMES = ("match1_000", "match10_000", "match11_000", "match12_000", "match13_000")


def main():
    files = []
    for name in NAMES:
        match, rally = name.split("_")
        files.append(base.fetch(f"tabletennis/videos/{name}.mp4", base.ROOT / "videos" / f"{name}.mp4"))
        files.append(base.fetch(f"tabletennis/all/{match}/csv/{rally}_ball.csv",
                                base.ROOT / "labels" / f"{name}_ball.csv"))
        print(name, "downloaded and hashed", flush=True)
    output = base.ROOT / "balltrack_dark_official_test_manifest.json"
    output.write_text(json.dumps({"revision": base.REVISION, "names": NAMES, "files": files}, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
