"""Development-only trajectory choice between public WASB 0.3 and 0.5 outputs."""

import json
from collections import Counter
from math import dist
from pathlib import Path


root = Path(r"local/workspace/research_tmp/BLURBALL_GAME22")
low = json.loads((root / "wasb_endpoint_thr03_pred.json").read_text())
high = json.loads((root / "wasb_endpoint_thr05_pred.json").read_text())


def kind(row):
    if not row["gt_vis"]:
        return "fp2" if row["pred_vis"] else "tn"
    if not row["pred_vis"]:
        return "fn"
    return "tp" if dist(row["pred_xy"], row["gt_xy"]) < 4 else "fp1"


def score(rows):
    c = Counter(kind(r) for r in rows)
    p = c["tp"] / (c["tp"] + c["fp1"] + c["fp2"])
    r = c["tp"] / (c["tp"] + c["fn"])
    return {**c, "f1": 2 * p * r / (p + r)}


def neighbor_reference(rows, idx):
    before = next((j for j in range(idx - 1, max(-1, idx - 4), -1)
                   if rows[j]["pred_vis"]), None)
    after = next((j for j in range(idx + 1, min(len(rows), idx + 4))
                  if rows[j]["pred_vis"]), None)
    if before is None or after is None:
        return None
    a, b = rows[before]["pred_xy"], rows[after]["pred_xy"]
    t = (idx - before) / (after - before)
    return [a[0] * (1 - t) + b[0] * t, a[1] * (1 - t) + b[1] * t]


all_low, all_high, all_choice, all_oracle = [], [], [], []
choices = Counter()
for clip in sorted(low):
    lrows, hrows = low[clip], high[clip]
    assert len(lrows) == len(hrows)
    for i, (lrow, hrow) in enumerate(zip(lrows, hrows)):
        assert lrow["frame_path"] == hrow["frame_path"]
        assert lrow["gt_xy"] == hrow["gt_xy"] and lrow["gt_vis"] == hrow["gt_vis"]
        ref = neighbor_reference(lrows, i)
        choice = lrow
        if ref is not None and lrow["pred_vis"] and hrow["pred_vis"]:
            if dist(hrow["pred_xy"], ref) < dist(lrow["pred_xy"], ref):
                choice = hrow
                choices[(kind(lrow), kind(hrow))] += 1
        oracle = hrow if kind(hrow) == "tp" and kind(lrow) != "tp" else lrow
        all_low.append(lrow)
        all_high.append(hrow)
        all_choice.append(choice)
        all_oracle.append(oracle)

result = {
    "protocol": "game22 development only; for both visible choose prediction closer to linear interpolation of nearest 0.3 visible neighbors within 3 Step3 frames; otherwise keep 0.3",
    "direct_03": score(all_low),
    "official_05": score(all_high),
    "neighbor_choice": score(all_choice),
    "per_frame_two_threshold_oracle": score(all_oracle),
    "changed_by_choice": {f"{a}->{b}": n for (a, b), n in choices.items()},
}
assert result["direct_03"]["tp"] == 3259
assert result["official_05"]["tp"] == 3212
(root / "game22_dual_threshold_probe.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
