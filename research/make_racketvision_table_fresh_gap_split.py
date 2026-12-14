"""Select table-tennis gap validation matches unused by prior gap probes."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).parent
GROUP = ROOT / "racketvision_group_split_v1.json"
PRIOR = ROOT / "sparse_gap_train_probe_2026-09-21.json"
OUTPUT = ROOT / "racketvision_table_fresh_gap_split_v2.json"


def main():
    group = json.loads(GROUP.read_text(encoding="utf-8"))
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    table = group["sports"]["tabletennis"]["splits"]
    clips = table["train"]["clips"] + table["val"]["clips"]
    all_matches = {match for match, _ in clips}
    previous_gap = {item["match"] for item in prior["sports"]["tabletennis"]["sources"]}
    v1_val = set(table["val"]["match_ids"])
    burned = previous_gap | v1_val
    candidates = sorted(all_matches - burned,
                        key=lambda match: hashlib.sha256(f"tabletennis/{match}".encode()).hexdigest())
    assert (len(all_matches), len(previous_gap), len(v1_val), len(burned), len(candidates)) == (45, 20, 9, 24, 21)
    val_matches = set(candidates[-9:])
    train_matches = all_matches - val_matches
    assert not val_matches & burned and len(train_matches) == 36
    result = {"revision": group["revision"],
              "selection": "last 9 SHA-256-ordered matches from official train excluding prior gap-evaluated matches",
              "prior_gap_probe_match_ids": sorted(previous_gap),
              "v1_gap_val_match_ids": sorted(v1_val),
              "burned_union_match_ids": sorted(burned),
              "splits": {
                  "train": {"match_ids": sorted(train_matches),
                            "clips": [pair for pair in clips if pair[0] in train_matches]},
                  "val": {"match_ids": sorted(val_matches),
                          "clips": [pair for pair in clips if pair[0] in val_matches]},
                  "test": table["test"],
              }}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {"matches": len(data["match_ids"]), "clips": len(data["clips"])}
                      for name, data in result["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
