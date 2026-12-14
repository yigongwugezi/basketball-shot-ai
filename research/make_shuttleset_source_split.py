"""Freeze a source-disjoint ShuttleSet split before model experiments."""

import hashlib
import json
from pathlib import Path

from audit_shuttleset_labels import read_csv
from fetch_shuttleset_labels import COMMIT, DEST


OUTPUT = Path(__file__).with_name("shuttleset_source_split_v1.json")
AUDIT = Path(__file__).with_name("shuttleset_label_audit_2026-09-21.json")


def main():
    meta = read_csv(DEST / "ShuttleSet/set/match.csv")
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    assert audit["commit"] == COMMIT and len(meta) == 44
    ordered = sorted(meta, key=lambda row: hashlib.sha256(
        row["url"].strip().encode("utf-8")).hexdigest())
    groups = {"train": ordered[:30], "val": ordered[30:37], "test": ordered[37:]}
    assert [len(group) for group in groups.values()] == [30, 7, 7]
    assert len({row["url"].strip() for row in meta}) == len(meta)
    result = {"dataset_commit": COMMIT,
              "group_key": "exact source video URL in ShuttleSet/set/match.csv",
              "assignment": "sort URLs by SHA-256 hex digest; first 30 train, next 7 val, last 7 test",
              "splits": {}}
    for name, rows in groups.items():
        records = [{"match_id": int(row["id"]), "video": row["video"],
                    "source_url": row["url"].strip(),
                    "url_sha256": hashlib.sha256(row["url"].strip().encode()).hexdigest(),
                    "event_rows": audit["match_event_counts"][row["video"]]}
                   for row in rows]
        result["splits"][name] = {
            "matches": records, "match_count": len(records),
            "event_rows": sum(row["event_rows"] for row in records),
            "unique_player_names": len({row[key].strip() for row in rows
                                        for key in ("winner", "loser")}),
        }
    players = {name: {row[key].strip() for row in rows
                      for key in ("winner", "loser")}
               for name, rows in groups.items()}
    result["exact_name_overlap"] = {
        "train_val": len(players["train"] & players["val"]),
        "train_test": len(players["train"] & players["test"]),
        "val_test": len(players["val"] & players["test"]),
    }
    urls = [row["source_url"] for group in result["splits"].values()
            for row in group["matches"]]
    assert len(urls) == len(set(urls))
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {key: value for key, value in group.items() if key != "matches"}
                      for name, group in result["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
