"""Prepare a tiny manifest for the frozen public-badminton replication."""

import json
import zipfile
from pathlib import Path


HERE = Path(__file__).parent
SOURCE = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
DEST = Path(r"local/experiments/public_badminton_selector_replication_v0")


def main():
    audit = json.loads((HERE / "public_badminton_hit_pair_audit_2026-09-24.json").read_text())
    samples = []
    DEST.mkdir(parents=True, exist_ok=True)
    for domain in ("am_singles", "am_doubles"):
        with zipfile.ZipFile(SOURCE / f"{domain}.zip") as archive:
            for row in audit["domains"][domain]["clips"]:
                if not row.get("ball_file"):
                    continue
                member = row["ball_file"]
                label = DEST / member
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_bytes(archive.read(member))
                parts = Path(row["video"]).parts
                match = parts[1]
                rally = Path(parts[-1]).stem
                video = SOURCE / "video_qa" / domain / match / parts[-1]
                if not video.exists():
                    raise FileNotFoundError(video)
                samples.append({"sport": "badminton", "domain": domain, "match": match,
                                "rally": rally, "video": str(video), "label": str(label)})
    manifest = {"dataset": "Kwyoke Badminton-hit-detection public amateur set",
                "dataset_revision": "7dad97e2da86332158319451ec5c2ab1a1f4a289",
                "official_split": "external_replication", "new_human_labels": 0,
                "samples": samples}
    output = DEST / "manifest.json"
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "clips": len(samples),
                      "label_bytes": sum(Path(row["label"]).stat().st_size for row in samples)}))


if __name__ == "__main__":
    main()
