"""Count paired 10px hit transitions on public RacketVision test annotations."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(r"local/data/public_data/downloads/racketvision_traj_audit/raw_protocol")
OUT = Path(__file__).with_name("racketvision_test_paired_hit_transitions_2026-09-28.json")


def main():
    info = json.loads((ROOT / "annotations/dataset_info.json").read_text())
    selected = set(map(int, info["splits"]["test"]))
    counts = defaultdict(Counter)
    for clip in info["clips"]:
        uid = int(clip["clip_uid"])
        if uid not in selected:
            continue
        sport, match, rally = clip["sport"], clip["match_id"], clip["round_id"]
        path = ROOT / sport / "interp_ball" / match / rally / "results.csv"
        with path.open(newline="") as stream:
            proxy = {int(row["Frame"]): row for row in csv.DictReader(stream)}
        ann = json.loads((ROOT / "annotations/clip_annot" / f"{uid}.json").read_text())["annotation"]
        for frame_text, row in ann.items():
            visible, x, y = row["ball"]
            frame = int(frame_text)
            if not int(visible) or frame not in proxy or frame + 1 not in proxy:
                continue
            old, new = proxy[frame], proxy[frame + 1]
            if not int(old["Visibility"]) or not int(new["Visibility"]):
                continue
            old_hit = math.dist((x, y), (float(old["X"]), float(old["Y"]))) <= 10
            new_hit = math.dist((x, y), (float(new["X"]), float(new["Y"]))) <= 10
            counts[sport][f"{int(old_hit)}->{int(new_hit)}"] += 1
    result = {sport: dict(sorted(group.items())) for sport, group in sorted(counts.items())}
    total = Counter()
    for group in counts.values():
        total.update(group)
    result["all"] = dict(sorted(total.items()))
    assert sum(total.values()) == 5104
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
