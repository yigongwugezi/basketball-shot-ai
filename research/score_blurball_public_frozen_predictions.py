"""Score one unchanged author prediction set against both public BlurBall label conventions."""

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path


ROOT = Path(r"local/data/public_data/downloads/blurball_public_audit_20260928")
CODE = ROOT / "blurball-main" / "src"
sys.path.insert(0, str(CODE))
from utils.evaluator import Evaluator  # noqa: E402


def labels(kind):
    out = {}
    with zipfile.ZipFile(ROOT / f"all_csv_{kind}_annotations.zip") as archive:
        for name in archive.namelist():
            if not name.endswith(".csv"):
                continue
            part = name.rsplit("/", 1)[-1].replace("_endpoint_csv_", "_csv_")
            game, _, clip = part.removesuffix(".csv").split("_")
            rows = list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))
            out[(game, clip)] = {int(r["Frame"]): r for r in rows}
    return out


def score(records, truth):
    evaluator = Evaluator({"runner": {"eval": {"dist_threshold": 4}}})
    for (game, clip), preds in sorted(records.items()):
        ann = truth[(game, clip)]
        assert set(map(int, preds)).issubset(ann), (game, clip, len(preds), len(ann))
        for frame_str, pred in sorted(preds.items()):
            row = ann[int(frame_str)]
            evaluator.eval_single_frame(
                (pred["x"], pred["y"]), bool(pred["visi"]), pred["score"],
                (float(row["X"]), float(row["Y"])), bool(int(row["Visibility"])))
    return {"TP": evaluator.tp_all, "TN": evaluator.tn_all,
            "FP1": evaluator.fp1_all, "FP2": evaluator.fp2_all, "FN": evaluator.fn_all,
            "precision": evaluator.prec, "recall": evaluator.recall,
            "F1": evaluator.f1, "accuracy": evaluator.accuracy, "AP": evaluator.ap,
            "RMSE_px": float(evaluator.rmse)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    records = {}
    for path in sorted((ROOT / "predictions").glob(f"{args.model}_*.json")):
        game, clip = path.stem.removeprefix(args.model + "_").split("_")
        records[(game, clip)] = json.loads(path.read_text())
    assert records
    kinds = {kind: labels(kind) for kind in ("endpoint", "midpoint")}
    by_game = defaultdict(dict)
    for game in sorted({k[0] for k in records}):
        subset = {key: value for key, value in records.items() if key[0] == game}
        for kind, truth in kinds.items():
            by_game[game][kind] = score(subset, truth)
    result = {"model": args.model, "games": len(by_game), "clips": len(records),
              "frames": sum(map(len, records.values())),
              "unpredicted_label_rows": sum(len(kinds["midpoint"][key]) - len(pred)
                                            for key, pred in records.items()),
              "protocol": "same author predictions; 4px strict; author Evaluator; no inference labels used",
              "by_game": by_game,
              "overall": {kind: score(records, truth) for kind, truth in kinds.items()}}
    out = Path(__file__).with_name(f"blurball_cross_convention_{args.model}_2026-09-28.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("model", "games", "clips", "frames", "overall")}, indent=2))


if __name__ == "__main__":
    main()
