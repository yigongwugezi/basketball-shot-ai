"""Inspect author PKL match coverage against official clip splits."""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path


class BallTrajectoryDataset:
    def __init__(self, samples=None, **_):
        self.samples = samples or []


root, pkl, sport = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
with pkl.open("rb") as stream:
    data = pickle.load(stream)
info = json.loads((root / "annotations/dataset_info.json").read_text())
split_by_uid = {int(uid): split for split, ids in info["splits"].items() for uid in ids}
clip_by_name = {(c["sport"], c["match_id"], c["round_id"]): int(c["clip_uid"]) for c in info["clips"]}
for name, samples in data.items():
    if not isinstance(samples, list):
        print(name, type(samples).__name__)
        continue
    counter, matches = Counter(), {"train": set(), "val": set(), "test": set()}
    for s in samples:
        uid = clip_by_name.get((str(s["sport"]), str(s["match"]), str(s["sequence"])))
        split = split_by_uid.get(uid, "unmapped")
        counter[split] += 1
        if split in matches:
            matches[split].add(str(s["match"]))
    print(sport, name, len(samples), dict(counter), {k: len(v) for k, v in matches.items()})
