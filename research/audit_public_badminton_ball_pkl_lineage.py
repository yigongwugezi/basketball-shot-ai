"""Check whether archived ball PKLs are independent of released ball CSV labels."""

import argparse
import csv
import io
import json
import pickle
import pickletools
import zipfile
from pathlib import Path


UNSAFE = {"GLOBAL", "STACK_GLOBAL", "REDUCE", "BUILD", "NEWOBJ", "NEWOBJ_EX", "OBJ", "INST"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(args.archives / f"{domain}.zip") as archive:
            for name in sorted(n for n in archive.namelist() if "/ball_trajectory/" in n and n.endswith(".pkl")):
                csv_name = name.replace(".pkl", "_ball.csv")
                if csv_name not in archive.namelist():
                    continue
                raw = archive.read(name)
                unsafe = {op.name for op, _, _ in pickletools.genops(raw)} & UNSAFE
                if unsafe:
                    raise ValueError((name, unsafe))
                value = pickle.loads(raw)
                assert isinstance(value, list) and len(value) == 2 and isinstance(value[0], dict)
                label_rows = list(csv.DictReader(io.StringIO(archive.read(csv_name).decode("utf-8-sig"))))
                visible = {int(row["Frame"]): (int(float(row["X"])), int(float(row["Y"])))
                           for row in label_rows if int(row["Visibility"]) == 1}
                exact = sum(frame in visible and tuple(xy) == visible[frame]
                            for frame, xy in value[0].items())
                results.append({"domain": domain, "pkl": name, "pkl_points": len(value[0]),
                                "csv_visible_points": len(visible), "exact_same_frame": exact,
                                "other_dict_points": len(value[1])})
    summary = {"paired_files": len(results), "pkl_points": sum(r["pkl_points"] for r in results),
               "csv_visible_points": sum(r["csv_visible_points"] for r in results),
               "exact_same_frame": sum(r["exact_same_frame"] for r in results),
               "all_equal": all(r["pkl_points"] == r["csv_visible_points"] == r["exact_same_frame"]
                                for r in results)}
    args.output.write_text(json.dumps({"summary": summary, "per_clip": results}, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
