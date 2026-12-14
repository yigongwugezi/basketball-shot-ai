"""Pin the already verified Batch29 human ball-label pack before inference."""

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(r"local/data/experiments/P_EYE_BATCH29_RELEASE_IDENTITY_GT_PILOT_V1")
GT = Path(r"local/data/experiments/P_EYE_BATCH29_IDENTITY_FINETUNE_PILOT_V1/batch29_release_identity_gt_verified.json")
OUT = Path(__file__).with_name("BATCH29_EXTERNAL_BALL_INPUT_MANIFEST_2026-09-21.json")
EXPECTED_GT_SHA = "7f6c347a8be715eed153996bee7649dad10af3470f1673d7944e9b1b839b8ff8"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if sha256(GT) != EXPECTED_GT_SHA:
        raise ValueError("verified labels changed")
    labels = json.loads(GT.read_text(encoding="utf-8"))
    if len(labels) != 105 or len({row["annotation_id"] for row in labels}) != 105:
        raise ValueError("annotation denominator changed")
    items = []
    for row in labels:
        if row["review_status"] != "VERIFIED":
            raise ValueError(f"not verified: {row['annotation_id']}")
        path = ROOT / row["image"]
        if not path.is_file():
            raise FileNotFoundError(path)
        items.append({"annotation_id": row["annotation_id"], "relative_path": row["image"],
                      "bytes": path.stat().st_size, "sha256": sha256(path),
                      "source_group": row["source_group"], "split": row["split"],
                      "ball_visible": row["ball_visible"]})
    counts = Counter(str(row["ball_visible"]) for row in labels)
    result = {"gt_path": str(GT), "gt_sha256": EXPECTED_GT_SHA,
              "images_root": str(ROOT), "images": items,
              "counts": {"frames": len(labels), "events": len({row["clip_id"] for row in labels}),
                         "source_groups": len({row["source_group"] for row in labels}),
                         "train_frames": sum(row["split"] == "train" for row in labels),
                         "development_frames": sum(row["split"] == "development" for row in labels),
                         "visible": counts["True"], "invisible": counts["False"],
                         "ambiguous": counts["None"]}}
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["counts"])


if __name__ == "__main__":
    main()
