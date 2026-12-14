"""Compare published ball visibility at hit and non-hit frames by match."""

import csv
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

root = Path(r"local/data/public_data/downloads/badminton_hit_detection_audit_20260924")
out = defaultdict(Counter)


def rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


for domain in ("am_singles", "am_doubles"):
    with zipfile.ZipFile(root / f"{domain}.zip") as archive:
        names = set(archive.namelist())
        for hit_path in sorted(p for p in names if "/player_hit/" in p and p.endswith(".csv")):
            match, suffix = hit_path.split("/player_hit/")
            stem = suffix.removesuffix(".mp4_player_hit.csv")
            ball_path = f"{match}/ball_trajectory/{stem}_ball.csv"
            if ball_path not in names:
                continue
            hit = {int(r["frame"]): int(r["player_hit"]) > 0 for r in rows(archive, hit_path)}
            for row in rows(archive, ball_path):
                frame = int(row["Frame"])
                out[match][("hit" if hit.get(frame) else "nonhit") +
                           ("_visible" if int(row["Visibility"]) == 1 else "_invisible")] += 1

result = {match: dict(count) for match, count in out.items()}
Path(__file__).with_name("public_hit_missingness_2026-09-24.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
