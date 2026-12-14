"""Inventory pinned RacketVision MP4s against all official split metadata."""

import json
from pathlib import Path
from urllib.request import urlopen

from audit_racketvision import REVISION, SPORTS, get


OUTPUT = Path(__file__).with_name("racketvision_video_inventory_2026-09-21.json")
TREE = ("https://huggingface.co/api/datasets/linfeng302/RacketVision/tree/"
        + REVISION + "/")


def main():
    info = json.loads(get("annotations/dataset_info.json"))
    metadata = {(item["sport"], item["match_id"], item["round_id"]): item
                for item in info["clips"]}
    result = {"revision": REVISION, "sports": {}, "videos": {}}
    for sport in SPORTS:
        splits = {name: {tuple(pair) for pair in json.loads(get(f"{sport}/info/{name}.json"))}
                  for name in ("train", "val", "test")}
        expected = set().union(*splits.values())
        with urlopen(TREE + sport + "/videos?limit=1000", timeout=30) as response:
            entries = json.load(response)
        found = {}
        malformed = []
        for entry in entries:
            path = entry["path"]
            filename = path.rsplit("/", 1)[-1]
            if entry["type"] != "file" or not filename.endswith(".mp4") or "_" not in filename:
                malformed.append(path)
                continue
            match, rally = filename[:-4].rsplit("_", 1)
            found[(match, rally)] = entry
        if set(found) != expected or malformed:
            raise ValueError(f"Video metadata mismatch for {sport}: missing {expected-set(found)}, extra {set(found)-expected}, malformed {malformed}")
        sizes = [entry["size"] for entry in found.values()]
        result["sports"][sport] = {"videos": len(found), "bytes": sum(sizes),
                                   "min_video_bytes": min(sizes), "max_video_bytes": max(sizes),
                                   "split_videos": {name: len(pairs) for name, pairs in splits.items()},
                                   "missing_dataset_info": sum((sport, *pair) not in metadata for pair in found),
                                   "zero_byte_videos": sum(size == 0 for size in sizes)}
        for (match, rally), entry in sorted(found.items()):
            split = next(name for name, pairs in splits.items() if (match, rally) in pairs)
            key = f"{sport}/{match}/{rally}"
            result["videos"][key] = {"path": entry["path"], "bytes": entry["size"],
                                     "official_split": split,
                                     "metadata_frames": metadata[(sport, match, rally)]["frame_number"]}
    result["total_videos"] = sum(value["videos"] for value in result["sports"].values())
    result["total_bytes"] = sum(value["bytes"] for value in result["sports"].values())
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"total_videos": result["total_videos"],
                      "total_bytes": result["total_bytes"], "sports": result["sports"]}, indent=2))


if __name__ == "__main__":
    main()
