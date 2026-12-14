"""Fetch a fixed, tiny, match-diverse RacketVision training subset."""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download


REVISION = "85157ca21faa2abca96d837dd2b963738029bcc8"
ROOT = Path(r"local/experiments/racketvision_selector_train_subset_v0")
OUTPUT = Path(__file__).with_name("racketvision_selector_train_subset_manifest_2026-09-27.json")
CLIPS = {
    "badminton": [("match180", "000"), ("match381", "000"), ("match179", "000"),
                  ("match58", "000"), ("match96", "000")],
    "tabletennis": [("match34", "001"), ("match39", "004"), ("match29", "006"),
                    ("match22", "013"), ("match40", "007")],
}


def main():
    files = []
    for sport, clips in CLIPS.items():
        for match, rally in clips:
            remote = [f"{sport}/videos/{match}_{rally}.mp4",
                      f"{sport}/all/{match}/csv/{rally}_ball.csv"]
            local = [Path(hf_hub_download(
                repo_id="linfeng302/RacketVision", repo_type="dataset", revision=REVISION,
                filename=name, local_dir=ROOT)) for name in remote]
            files.append({"sport": sport, "match": match, "rally": rally,
                          "video": str(local[0]), "label": str(local[1]),
                          "bytes": sum(path.stat().st_size for path in local)})
            print(sport, match, rally, "complete", flush=True)
    output = {"dataset": "RacketVision", "revision": REVISION, "official_split": "train",
              "selection": "five smallest videos from distinct matches per sport",
              "new_human_labels": 0, "files": files,
              "total_bytes": sum(item["bytes"] for item in files)}
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"clips": len(files), "total_bytes": output["total_bytes"]}))


if __name__ == "__main__":
    main()
